"""
calibration_check.py

Everything in cost_sensitivity.py assumes the model's predicted
probabilities mean what we're treating them as meaning -- that a
transaction scored 0.7 really is abuse about 70% of the time. If the
model is poorly calibrated (e.g. systematically overconfident), the whole
threshold-selection exercise is built on a shaky number, even if ranking
(AUC) is excellent. AUC only cares about ORDER, not whether the actual
probability values are trustworthy -- calibration is a different, and
for a cost-based decision, more important property.

This bins predictions into deciles and compares predicted probability
to actual observed abuse rate in each bin (a reliability diagram in
table form), plus the Brier score (lower is better-calibrated).
"""

import pandas as pd
import numpy as np
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import brier_score_loss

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


def prepare_X_y(df):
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

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    model = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, enable_categorical=True,
        tree_method="hist", eval_metric="aucpr", random_state=42,
    )
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]

    brier = brier_score_loss(y_test, probs)
    print(f"Brier score: {brier:.4f} (0 = perfect calibration, 0.25 = uninformative baseline "
          f"for a ~50% base rate; lower is better)\n")

    # Reliability table: bin into deciles of predicted probability
    bins = pd.qcut(probs, q=10, duplicates="drop")
    reliability_df = pd.DataFrame({"predicted_prob": probs, "actual": y_test.values, "bin": bins})
    summary = reliability_df.groupby("bin", observed=True).agg(
        mean_predicted=("predicted_prob", "mean"),
        actual_abuse_rate=("actual", "mean"),
        n=("actual", "size"),
    )
    summary["abs_gap"] = (summary["mean_predicted"] - summary["actual_abuse_rate"]).abs()

    print("Reliability table (bin-by-bin, predicted vs actual):")
    print(summary.to_string())

    print(f"\nMean absolute calibration gap across bins: {summary['abs_gap'].mean():.4f}")
    print("(A gap under ~0.05 per bin is generally considered well-calibrated for "
          "a cost-sensitive decision like ours. Larger gaps mean the raw probabilities "
          "shouldn't be trusted at face value for dollar-cost calculations, even if "
          "ranking/AUC is excellent.)")


if __name__ == "__main__":
    main()
