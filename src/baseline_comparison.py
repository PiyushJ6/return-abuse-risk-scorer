"""
baseline_comparison.py

Tests whether XGBoost's complexity for Stage 1 is actually earning its
keep, rather than assuming a fancier model is automatically better -- the
same discipline we applied to Stage 2's near-deterministic rule (a shallow
tree nearly matched full model performance there). If logistic regression
gets close to XGBoost's numbers here too, that's worth disclosing honestly
in the README as a sign the problem may be simpler than the model suggests.
If XGBoost meaningfully outperforms, that's a genuine justification for
using it -- also worth stating explicitly rather than assuming.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")

DROP_COLS = [
    "order_id", "customer_id", "order_date", "return_date",
    "abuse_type", "abuse_label", "is_abuse",
    "total_returns_lifetime", "return_rate_pct", "customer_support_contacts",
]
CATEGORICAL_COLS = [
    "customer_segment", "country", "platform", "device_type",
    "payment_method", "product_category", "return_reason", "shipping_carrier",
]
THRESHOLD = 0.40


def prepare_X_y(df: pd.DataFrame, for_xgb: bool):
    y = df["is_abuse"]
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    if for_xgb:
        for col in CATEGORICAL_COLS:
            X[col] = X[col].astype("category")
    return X, y


def main():
    train_df = pd.read_csv(TRAIN_PATH, parse_dates=["order_date", "return_date"])
    test_df = pd.read_csv(TEST_PATH, parse_dates=["order_date", "return_date"])

    # --- XGBoost (existing model, retrained here for a clean side-by-side) ---
    X_train_xgb, y_train = prepare_X_y(train_df, for_xgb=True)
    X_test_xgb, y_test = prepare_X_y(test_df, for_xgb=True)

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_model = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, enable_categorical=True,
        tree_method="hist", eval_metric="aucpr", random_state=42,
    )
    xgb_model.fit(X_train_xgb, y_train)
    xgb_probs = xgb_model.predict_proba(X_test_xgb)[:, 1]

    # --- Logistic Regression baseline ---
    X_train_lr, _ = prepare_X_y(train_df, for_xgb=False)
    X_test_lr, _ = prepare_X_y(test_df, for_xgb=False)

    numeric_cols = [c for c in X_train_lr.columns if c not in CATEGORICAL_COLS]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ])
    lr_pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    lr_pipeline.fit(X_train_lr, y_train)
    lr_probs = lr_pipeline.predict_proba(X_test_lr)[:, 1]

    # --- Compare ---
    def report(name, probs):
        roc_auc = roc_auc_score(y_test, probs)
        pr_auc = average_precision_score(y_test, probs)
        preds = (probs >= THRESHOLD).astype(int)
        precision = precision_score(y_test, preds, zero_division=0)
        recall = recall_score(y_test, preds, zero_division=0)
        print(f"{name}:")
        print(f"  ROC-AUC:   {roc_auc:.4f}")
        print(f"  PR-AUC:    {pr_auc:.4f}")
        print(f"  Precision @ {THRESHOLD}: {precision:.4f}")
        print(f"  Recall    @ {THRESHOLD}: {recall:.4f}")
        return roc_auc, pr_auc

    print("=" * 60)
    xgb_roc, xgb_pr = report("XGBoost (current production model)", xgb_probs)
    print()
    lr_roc, lr_pr = report("Logistic Regression baseline", lr_probs)
    print("=" * 60)

    print(f"\nGap: XGBoost PR-AUC exceeds Logistic Regression by "
          f"{(xgb_pr - lr_pr):.4f} ({(xgb_pr - lr_pr) / lr_pr * 100:.1f}% relative)")
    if xgb_pr - lr_pr < 0.02:
        print("NOTE: Gap is small -- worth disclosing that a simpler model gets "
              "you most of the way there, similar to the Stage 2 finding.")
    else:
        print("NOTE: Gap is meaningful -- XGBoost's non-linearity/interaction "
              "modeling is earning its complexity here.")


if __name__ == "__main__":
    main()
