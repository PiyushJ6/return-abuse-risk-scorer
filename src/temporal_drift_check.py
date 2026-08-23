"""
temporal_drift_check.py

The README already claims "real deployment would need continuous
relabeling as abuse patterns evolve" as a limitation. That's currently an
assertion, not a finding. This checks it directly: split the test period
(2023-07-14 to 2023-12-02) into monthly buckets and see whether
precision/recall at our locked threshold (0.40) holds steady or degrades
over time. Either result is useful -- if it holds steady, that's evidence
the model generalizes better than we assumed; if it degrades, that
supports the disclosed limitation with an actual number instead of a
hand-wave.
"""

import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
THRESHOLD = 0.40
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
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    model = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, enable_categorical=True,
        tree_method="hist", eval_metric="aucpr", random_state=42,
    )
    model.fit(X_train, y_train)

    X_test, y_test = prepare_X_y(test_df)
    test_df = test_df.copy()
    test_df["predicted_prob"] = model.predict_proba(X_test)[:, 1]
    test_df["month"] = test_df["order_date"].dt.to_period("M")

    print(f"{'month':>10} | {'n':>6} | {'abuse_rate':>10} | {'precision':>9} | {'recall':>7}")
    results = []
    for month, group in test_df.groupby("month"):
        y_true_month = group["is_abuse"]
        preds_month = (group["predicted_prob"] >= THRESHOLD).astype(int)
        precision = precision_score(y_true_month, preds_month, zero_division=0)
        recall = recall_score(y_true_month, preds_month, zero_division=0)
        abuse_rate = y_true_month.mean()
        results.append({"month": str(month), "n": len(group), "abuse_rate": abuse_rate,
                         "precision": precision, "recall": recall})
        print(f"{str(month):>10} | {len(group):6,} | {abuse_rate:10.3f} | {precision:9.3f} | {recall:7.3f}")

    results_df = pd.DataFrame(results)
    precision_range = results_df["precision"].max() - results_df["precision"].min()
    recall_range = results_df["recall"].max() - results_df["recall"].min()
    print(f"\nPrecision range across months: {precision_range:.3f}")
    print(f"Recall range across months: {recall_range:.3f}")
    if precision_range < 0.03 and recall_range < 0.03:
        print("Performance is stable across the test period -- no meaningful drift detected "
              "within this window. Worth updating the README limitation to reflect this.")
    else:
        print("Meaningful variation detected across months -- supports the disclosed "
              "concept-drift limitation with an actual measured range.")


if __name__ == "__main__":
    main()
