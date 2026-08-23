"""
ablation_retrain.py

Continuing the same feature audit discipline as before: customer_support_contacts
dominated the Stage 1 model (54.6% of feature importance) despite never being
checked in the original leakage pass. That's an audit gap, not a green light.

This script:
1. Tests customer_support_contacts (and a couple of other candidates) for
   single-feature AUC, the same way we tested total_returns_lifetime and
   return_rate_pct earlier.
2. Retrains Stage 1 WITHOUT customer_support_contacts (if confirmed
   suspicious) to see what a genuinely defensible performance number looks
   like once the near-deterministic shortcut is removed.
"""

import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score, recall_score
)

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")

DROP_COLS = [
    "order_id", "customer_id", "order_date", "return_date",
    "abuse_type", "abuse_label", "is_abuse",
    "total_returns_lifetime", "return_rate_pct",  # confirmed leakage, round 1
    "customer_support_contacts",  # suspected leakage, round 2 -- testing below
]

CATEGORICAL_COLS = [
    "customer_segment", "country", "platform", "device_type",
    "payment_method", "product_category", "return_reason", "shipping_carrier",
]


def single_feature_auc_check(df: pd.DataFrame):
    y = (df["abuse_label"] != 0).astype(int)
    print("Single-feature AUC check on remaining top features:")
    for col in ["customer_support_contacts", "previous_dispute_count",
                "avg_order_value_usd", "tracking_number_valid", "item_returned_opened"]:
        auc = roc_auc_score(y, df[col])
        print(f"  {col}: AUC = {auc:.4f}")


def prepare_X_y(df: pd.DataFrame, drop_cols):
    y = df["is_abuse"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    for col in CATEGORICAL_COLS:
        if col in X.columns:
            X[col] = X[col].astype("category")
    return X, y


def main():
    train_df = pd.read_csv(TRAIN_PATH, parse_dates=["order_date", "return_date"])
    test_df = pd.read_csv(TEST_PATH, parse_dates=["order_date", "return_date"])

    single_feature_auc_check(train_df)

    X_train, y_train = prepare_X_y(train_df, DROP_COLS)
    X_test, y_test = prepare_X_y(test_df, DROP_COLS)

    print(f"\nRetraining WITHOUT customer_support_contacts. "
          f"Features used ({len(X_train.columns)}): {list(X_train.columns)}")

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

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
    print(f"\nHeld-out ROC-AUC (without customer_support_contacts): {roc_auc:.4f}")
    print(f"Held-out PR-AUC  (without customer_support_contacts): {pr_auc:.4f}")

    print("\nPrecision / Recall at various thresholds:")
    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
        preds = (test_probs >= threshold).astype(int)
        p = precision_score(y_test, preds, zero_division=0)
        r = recall_score(y_test, preds, zero_division=0)
        n_flagged = preds.sum()
        print(f"  threshold={threshold:.1f} | precision={p:.3f} | recall={r:.3f} | "
              f"flagged={n_flagged:,} ({n_flagged / len(preds) * 100:.1f}% of test set)")

    importances = pd.Series(model.feature_importances_, index=X_train.columns)
    print("\nTop 10 features by importance (post-ablation):")
    print(importances.sort_values(ascending=False).head(10).to_string())


if __name__ == "__main__":
    main()
