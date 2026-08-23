"""
train_stage1_model.py

Step 3 of the Return & Abuse Risk Scorer pipeline.

Trains the Stage 1 binary gate (Legitimate vs Abuse) on the TIME-BASED
train/test split from the previous step. Deliberately EXCLUDES
total_returns_lifetime and return_rate_pct -- both showed near-perfect
single-feature AUC in the leakage check (0.9463 and 0.9996), which is a
strong signal of label leakage in the synthetic data generation process,
not genuine predictive signal. Using them would produce numbers that
look great but aren't honest or defensible.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_recall_curve, roc_auc_score, average_precision_score,
    precision_score, recall_score, confusion_matrix
)

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")

# Columns deliberately excluded, and why
DROP_COLS = [
    "order_id", "customer_id",            # identifiers, not features
    "order_date", "return_date",          # raw dates -- days_to_return already captures the useful signal
    "abuse_type", "abuse_label", "is_abuse",  # targets
    "total_returns_lifetime", "return_rate_pct",  # LEAKAGE -- see docstring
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


def main():
    train_df = pd.read_csv(TRAIN_PATH, parse_dates=["order_date", "return_date"])
    test_df = pd.read_csv(TEST_PATH, parse_dates=["order_date", "return_date"])

    X_train, y_train = prepare_X_y(train_df)
    X_test, y_test = prepare_X_y(test_df)

    print(f"Features used ({len(X_train.columns)}): {list(X_train.columns)}")

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"\nClass imbalance ratio (legit:abuse) -> scale_pos_weight = {scale_pos_weight:.2f}")

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        enable_categorical=True,
        tree_method="hist",
        eval_metric="aucpr",
        random_state=42,
    )
    model.fit(X_train, y_train)

    test_probs = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, test_probs)
    pr_auc = average_precision_score(y_test, test_probs)
    print(f"\nHeld-out ROC-AUC: {roc_auc:.4f}")
    print(f"Held-out PR-AUC:  {pr_auc:.4f}")

    # Show precision/recall across a few thresholds so we can pick one deliberately
    # in the next step, rather than defaulting to 0.5
    print("\nPrecision / Recall at various thresholds:")
    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
        preds = (test_probs >= threshold).astype(int)
        p = precision_score(y_test, preds, zero_division=0)
        r = recall_score(y_test, preds, zero_division=0)
        n_flagged = preds.sum()
        print(f"  threshold={threshold:.1f} | precision={p:.3f} | recall={r:.3f} | "
              f"flagged={n_flagged:,} ({n_flagged / len(preds) * 100:.1f}% of test set)")

    # Feature importance (quick check, SHAP comes in a later step)
    importances = pd.Series(model.feature_importances_, index=X_train.columns)
    print("\nTop 10 features by importance:")
    print(importances.sort_values(ascending=False).head(10).to_string())

    model.save_model("evaluation/stage1_model.json")
    print("\nSaved model to evaluation/stage1_model.json")


if __name__ == "__main__":
    main()
