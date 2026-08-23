"""
baseline_cost_comparison.py

The aggregate PR-AUC gap between XGBoost and logistic regression looked
small (1.1% relative). But PR-AUC averages over every possible threshold;
we only operate at one (0.40). This computes the EXACT false positive/
false negative counts and real dollar cost for both models at that single
threshold, using the same cost model as cost_sensitivity.py -- this is
the actual justification (or lack of one) for using XGBoost over a much
simpler, more interpretable baseline.
"""

import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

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
FP_COST_USD = 50.0  # same moderate/churn-adjusted assumption used to pick this threshold


def prepare_X_y(df, for_xgb):
    y = df["is_abuse"]
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    if for_xgb:
        for col in CATEGORICAL_COLS:
            X[col] = X[col].astype("category")
    return X, y


def cost_at_threshold(y_true, probs, refund_amounts, threshold):
    preds = (probs >= threshold).astype(int)
    fp = (preds == 1) & (y_true.values == 0)
    fn = (preds == 0) & (y_true.values == 1)
    fp_count = fp.sum()
    fn_dollar_lost = refund_amounts[fn].sum()
    fp_dollar_cost = fp_count * FP_COST_USD
    total_cost = fn_dollar_lost + fp_dollar_cost
    return {
        "fp_count": int(fp_count), "fn_count": int(fn.sum()),
        "fn_dollar_lost": fn_dollar_lost, "fp_dollar_cost": fp_dollar_cost,
        "total_cost": total_cost,
    }


def main():
    train_df = pd.read_csv(TRAIN_PATH, parse_dates=["order_date", "return_date"])
    test_df = pd.read_csv(TEST_PATH, parse_dates=["order_date", "return_date"])
    refund_amounts = test_df["refund_amount_requested_usd"].values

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

    xgb_cost = cost_at_threshold(y_test, xgb_probs, refund_amounts, THRESHOLD)
    lr_cost = cost_at_threshold(y_test, lr_probs, refund_amounts, THRESHOLD)

    print(f"At threshold {THRESHOLD} (FP cost assumption: ${FP_COST_USD}/incident):\n")
    for name, c in [("XGBoost", xgb_cost), ("Logistic Regression", lr_cost)]:
        print(f"{name}:")
        print(f"  False positives: {c['fp_count']:,} (${c['fp_dollar_cost']:,.0f})")
        print(f"  False negatives: {c['fn_count']:,} (${c['fn_dollar_lost']:,.0f} in missed abuse)")
        print(f"  Total cost: ${c['total_cost']:,.0f}")
        print()

    savings = lr_cost["total_cost"] - xgb_cost["total_cost"]
    pct_savings = savings / lr_cost["total_cost"] * 100
    print(f"XGBoost saves ${savings:,.0f} ({pct_savings:.1f}%) over the logistic "
          f"regression baseline at this operating threshold, on this test period alone.")


if __name__ == "__main__":
    main()
