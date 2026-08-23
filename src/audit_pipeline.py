"""
audit_pipeline.py

Step 7: The decision pipeline that Streamlit (and a real deployment) would
call per-transaction. Combines:
  Stage 1 (binary abuse gate, threshold 0.40) ->
  Risk tier (Low/Moderate/High/Extreme, derived from cost-sensitivity sweep) ->
  Stage 2 (routing model, only runs if Stage 1 flags) ->
  SHAP explanation (with fallback if it fails) ->
  a structured audit record logged to disk

This is the single place "failure recovery" behavior lives:
- SHAP explanation fails/times out -> falls back to global feature
  importances, logged as 'explanation_unavailable', never blocks the
  actual flag/no-flag decision
- Missing/null feature values -> imputed with a documented default,
  logged as 'missing_value_imputed'
- Everything is logged whether or not a fallback fired, so the audit
  trail is complete either way
"""

import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
import shap

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
AUDIT_LOG_PATH = Path("evaluation/audit_log.jsonl")
STAGE1_THRESHOLD = 0.40
MODEL_VERSION = "return-abuse-scorer-v1"

DROP_COLS = [
    "order_id", "customer_id", "order_date", "return_date",
    "abuse_type", "abuse_label", "is_abuse",
    "total_returns_lifetime", "return_rate_pct", "customer_support_contacts",
]
CATEGORICAL_COLS = [
    "customer_segment", "country", "platform", "device_type",
    "payment_method", "product_category", "return_reason", "shipping_carrier",
]
REMEDIATION_ACTIONS = {
    "Fraudulent Return": "Hold refund; require photo evidence; escalate to manual review",
    "Policy Abuser": "Approve return; flag account for return-limit policy",
    "Wardrobing": "Approve return at reduced refund if item shows use, else deny",
}
# NOTE: imputation defaults are computed FROM TRAINING DATA (mode for
# categorical, median for numeric) in train_models() below, not hardcoded.
# An earlier version used a hardcoded "unknown" placeholder for categoricals,
# which crashed XGBoost at inference time -- it validates categorical inputs
# against the exact category set seen during training, and "unknown" was
# never one of them. Caught by test_failure_recovery.py, fixed here.

# ---------------------------------------------------------------------------
# Risk tiers
#
# These boundaries are NOT arbitrary UI choices -- they're pulled directly
# from the three-scenario cost-sensitivity sweep already in the README:
#
#   FP cost $8   (support-only)  -> optimal threshold 0.10
#   FP cost $50  (moderate, CHOSEN as production threshold) -> 0.40
#   FP cost $150 (high)          -> optimal threshold 0.60
#
# So each tier boundary answers a real question: "would this transaction
# still get flagged if we assumed false positives were this expensive?"
#   Low       < 0.10  : wouldn't flag even under the cheapest FP-cost view
#   Moderate  0.10-0.40: would flag under the cheap view, not the locked one
#   High      0.40-0.60: flags at the locked production threshold
#   Extreme   >= 0.60  : would still flag even under the most conservative
#                         (most FP-averse) cost assumption
#
# STAGE1_THRESHOLD (0.40) remains the sole authority for the binary
# flagged/approved decision and for whether Stage 2 runs -- tiers are an
# additive enrichment layer on top of that decision, not a replacement.
# ---------------------------------------------------------------------------
RISK_TIER_BOUNDARIES = [
    (0.10, "Low"),
    (0.40, "Moderate"),
    (0.60, "High"),
    (1.01, "Extreme"),  # 1.01 so prob == 1.0 still falls in this bucket
]

TIER_BASE_ACTIONS = {
    "Low": "Auto-approve",
    "Moderate": "Approve; flag account for monitoring (no action taken yet)",
    # "High" action comes from Stage 2's predicted abuse type via REMEDIATION_ACTIONS.
    # "Extreme" action below is ONLY applied when predicted_type == "Fraudulent Return"
    # (see score_transaction) -- a high-confidence Policy Abuser or Wardrobing case
    # still gets its normal type-specific action, not this override. Confidence that
    # something IS abuse and the severity the abuse warrants are different axes.
    "Extreme": "Immediate block -- escalate to fraud team; do not release refund pending investigation",
}


def get_risk_tier(prob: float) -> str:
    for boundary, tier in RISK_TIER_BOUNDARIES:
        if prob < boundary:
            return tier
    return "Extreme"  # unreachable given the 1.01 sentinel, kept as a safe fallback


def prepare_X_y(df: pd.DataFrame, is_abuse_col="is_abuse"):
    y = df[is_abuse_col] if is_abuse_col in df.columns else None
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    for col in CATEGORICAL_COLS:
        if col in X.columns:
            X[col] = X[col].astype("category")
    return X, y


def train_models():
    train_df = pd.read_csv(TRAIN_PATH, parse_dates=["order_date", "return_date"])

    X_train, y_train = prepare_X_y(train_df)
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    stage1 = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, enable_categorical=True,
        tree_method="hist", eval_metric="aucpr", random_state=42,
    )
    stage1.fit(X_train, y_train)

    train_abuse = train_df[train_df["abuse_label"] != 0].copy()
    X_train2, _ = prepare_X_y(train_abuse, is_abuse_col=None)
    encoder = LabelEncoder()
    y_train2 = encoder.fit_transform(train_abuse["abuse_type"])
    stage2 = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        enable_categorical=True, tree_method="hist",
        objective="multi:softprob", num_class=len(encoder.classes_),
        eval_metric="mlogloss", random_state=42,
    )
    stage2.fit(X_train2, y_train2)

    explainer = shap.TreeExplainer(stage1)

    # Per-column imputation defaults, computed from training data -- guaranteed
    # to be valid values (mode is always a category XGBoost has seen; median is
    # always a plausible numeric value for that specific column).
    training_defaults = {}
    for col in X_train.columns:
        if col in CATEGORICAL_COLS:
            training_defaults[col] = X_train[col].mode(dropna=True).iloc[0]
        else:
            training_defaults[col] = X_train[col].median()

    return stage1, stage2, encoder, explainer, list(X_train.columns), training_defaults


def score_transaction(row: pd.Series, stage1, stage2, encoder, explainer, feature_cols,
                       training_defaults: dict) -> dict:
    """
    Scores a single transaction end-to-end and returns a structured audit
    record. Every failure path logs a status instead of raising, so a bad
    row degrades gracefully instead of crashing the whole batch/demo.
    """
    audit = {
        "order_id": row.get("order_id", "unknown"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": MODEL_VERSION,
        "fallbacks_triggered": [],
    }

    # Build feature row, imputing missing values with documented defaults
    X_row = pd.DataFrame([{col: row.get(col, np.nan) for col in feature_cols}])
    for col in feature_cols:
        if pd.isna(X_row[col].iloc[0]):
            X_row[col] = training_defaults[col]
            audit["fallbacks_triggered"].append(
                f"missing_value_imputed:{col} (used training "
                f"{'mode' if col in CATEGORICAL_COLS else 'median'}={training_defaults[col]})"
            )
    for col in CATEGORICAL_COLS:
        if col in X_row.columns:
            X_row[col] = X_row[col].astype("category")

    # Stage 1
    stage1_prob = float(stage1.predict_proba(X_row)[0, 1])
    flagged = stage1_prob >= STAGE1_THRESHOLD
    audit["stage1_probability"] = round(stage1_prob, 4)
    audit["stage1_threshold"] = STAGE1_THRESHOLD
    audit["decision"] = "flagged" if flagged else "approved"

    # Risk tier -- additive enrichment on top of the flagged/approved decision.
    # Boundaries sourced from the cost-sensitivity sweep (see comment above
    # RISK_TIER_BOUNDARIES). Note High/Extreme always imply flagged == True
    # and Low/Moderate always imply flagged == False, by construction, since
    # the Moderate/High boundary (0.40) IS the STAGE1_THRESHOLD.
    risk_tier = get_risk_tier(stage1_prob)
    audit["risk_tier"] = risk_tier

    # SHAP explanation, with fallback
    try:
        shap_values = explainer(X_row)
        contributions = pd.Series(shap_values.values[0], index=X_row.columns)
        top = contributions.abs().sort_values(ascending=False).head(3)
        audit["top_features"] = [
            {"feature": f, "value": str(X_row.iloc[0][f]), "shap_contribution": round(float(contributions[f]), 3)}
            for f in top.index
        ]
        audit["explanation_status"] = "ok"
    except Exception as e:
        audit["fallbacks_triggered"].append("explanation_unavailable")
        audit["explanation_status"] = f"unavailable: {e}"
        importances = pd.Series(stage1.feature_importances_, index=feature_cols)
        audit["top_features"] = [
            {"feature": f, "fallback_global_importance": round(float(importances[f]), 4)}
            for f in importances.sort_values(ascending=False).head(3).index
        ]

    # Stage 2, only if flagged (i.e. risk_tier is High or Extreme)
    if flagged:
        try:
            stage2_pred = stage2.predict(X_row)[0]
            predicted_type = encoder.inverse_transform([stage2_pred])[0]
            audit["predicted_abuse_type"] = predicted_type

            if risk_tier == "Extreme" and predicted_type == "Fraudulent Return":
                # The blanket "immediate block" override is scoped to
                # Fraudulent Return specifically -- NOT to Extreme confidence
                # in general. A high-confidence Policy Abuser or Wardrobing
                # prediction is still just that: a repeat abuser or a
                # use-and-return case, not something warranting fraud-team
                # escalation. Confidence that this IS abuse and severity of
                # the abuse are different axes; only fraud (not policy abuse
                # or wardrobing) gets the stricter override even at high
                # confidence.
                audit["recommended_action"] = TIER_BASE_ACTIONS["Extreme"]
            else:
                audit["recommended_action"] = REMEDIATION_ACTIONS.get(predicted_type, "Manual review")
        except Exception as e:
            audit["fallbacks_triggered"].append("stage2_unavailable")
            audit["predicted_abuse_type"] = None
            audit["recommended_action"] = "Manual review (routing model unavailable)"
    else:
        audit["predicted_abuse_type"] = None
        audit["recommended_action"] = TIER_BASE_ACTIONS.get(risk_tier, "Manual review")

    return audit


def main():
    stage1, stage2, encoder, explainer, feature_cols, training_defaults = train_models()

    test_df = pd.read_csv(TEST_PATH, parse_dates=["order_date", "return_date"])
    sample = test_df.sample(n=10, random_state=7)

    AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_LOG_PATH, "w") as f:
        for _, row in sample.iterrows():
            record = score_transaction(row, stage1, stage2, encoder, explainer, feature_cols, training_defaults)
            f.write(json.dumps(record) + "\n")
            print(json.dumps(record, indent=2))
            print("---")

    print(f"\nSaved {len(sample)} audit records to {AUDIT_LOG_PATH}")


if __name__ == "__main__":
    main()
