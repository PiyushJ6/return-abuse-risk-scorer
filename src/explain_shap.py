"""
explain_shap.py

Step 5: Explainability. Computes SHAP values for the Stage 1 model (at the
chosen threshold 0.40) and:
1. Reports global feature importance (mean |SHAP value|) -- sanity-checks
   against the built-in feature_importances_ we already saw.
2. Picks one real flagged transaction from the test set and explains it in
   plain language -- this becomes your README example and demo screenshot.
3. Includes a fallback path: if SHAP computation fails or times out for a
   given row (rare, but the kind of thing that should degrade gracefully
   rather than crash), log it and fall back to reporting the raw feature
   importances for that decision instead of blocking.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from xgboost import XGBClassifier
import shap

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
CHOSEN_THRESHOLD = 0.40

DROP_COLS = [
    "order_id", "customer_id", "order_date", "return_date",
    "abuse_type", "abuse_label", "is_abuse",
    "total_returns_lifetime", "return_rate_pct", "customer_support_contacts",
]
CATEGORICAL_COLS = [
    "customer_segment", "country", "platform", "device_type",
    "payment_method", "product_category", "return_reason", "shipping_carrier",
]


def prepare_X_y(df: pd.DataFrame):
    y = df["is_abuse"]
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype("category")
    return X, y


def explain_one_row(explainer, X_row: pd.DataFrame, model, order_id: str):
    """
    Explains a single row, with a graceful fallback if SHAP computation
    fails -- this is exactly the kind of failure-recovery behavior the
    audit trail is meant to capture, not something to leave unhandled.
    """
    try:
        shap_values = explainer(X_row)
        contributions = pd.Series(shap_values.values[0], index=X_row.columns)
        top_contributors = contributions.abs().sort_values(ascending=False).head(5)
        explanation_status = "ok"
        top_features = [
            {"feature": feat, "value": X_row.iloc[0][feat], "shap_contribution": contributions[feat]}
            for feat in top_contributors.index
        ]
    except Exception as e:
        explanation_status = f"explanation_unavailable: {e}"
        top_features = []
        # Fallback: use model's global feature importances instead of a per-row explanation
        importances = pd.Series(model.feature_importances_, index=X_row.columns)
        top_features = [
            {"feature": feat, "value": X_row.iloc[0][feat], "shap_contribution": None,
             "fallback_global_importance": importances[feat]}
            for feat in importances.sort_values(ascending=False).head(5).index
        ]

    return {"order_id": order_id, "status": explanation_status, "top_features": top_features}


def main():
    train_df = pd.read_csv(TRAIN_PATH, parse_dates=["order_date", "return_date"])
    test_df = pd.read_csv(TEST_PATH, parse_dates=["order_date", "return_date"])

    X_train, y_train = prepare_X_y(train_df)
    X_test, y_test = prepare_X_y(test_df)

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    model = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, enable_categorical=True,
        tree_method="hist", eval_metric="aucpr", random_state=42,
    )
    model.fit(X_train, y_train)

    test_probs = model.predict_proba(X_test)[:, 1]
    flagged_mask = test_probs >= CHOSEN_THRESHOLD
    true_positive_mask = flagged_mask & (y_test.values == 1)

    print(f"Flagged at threshold {CHOSEN_THRESHOLD}: {flagged_mask.sum():,}")
    print(f"True positives among flagged: {true_positive_mask.sum():,}")

    explainer = shap.TreeExplainer(model)

    # Global importance via SHAP (cross-check against feature_importances_)
    sample_idx = np.random.RandomState(42).choice(len(X_test), size=min(2000, len(X_test)), replace=False)
    shap_values_sample = explainer(X_test.iloc[sample_idx])
    global_importance = pd.Series(
        np.abs(shap_values_sample.values).mean(axis=0), index=X_test.columns
    ).sort_values(ascending=False)
    print("\nGlobal SHAP importance (top 10):")
    print(global_importance.head(10).to_string())

    # Worked example: first true positive in the test set
    tp_indices = np.where(true_positive_mask)[0]
    if len(tp_indices) > 0:
        example_idx = tp_indices[0]
        example_row = X_test.iloc[[example_idx]]
        example_order_id = test_df.iloc[example_idx]["order_id"]
        example_abuse_type = test_df.iloc[example_idx]["abuse_type"]

        result = explain_one_row(explainer, example_row, model, example_order_id)

        print(f"\n--- Worked example: {result['order_id']} (true label: {example_abuse_type}) ---")
        print(f"Model flagged this as abuse with probability {test_probs[example_idx]:.3f}")
        print(f"Explanation status: {result['status']}")
        for feat_info in result["top_features"]:
            print(f"  {feat_info}")
    else:
        print("\nNo true positives found at this threshold in the sample -- check threshold/data.")


if __name__ == "__main__":
    main()
