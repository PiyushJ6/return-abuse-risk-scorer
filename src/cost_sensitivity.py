"""
cost_sensitivity.py

Fixes two gaps in the first cost pass:
1. The threshold sweep started at 0.10 and cost was still falling at that
   edge -- meaning we hadn't found the true minimum, just the boundary of
   what we tested. This sweeps from near-zero up.
2. A single $8/incident false-positive cost assumption is fragile: given
   refund amounts average in the hundreds of dollars, that asymmetry
   mechanically pushes the "optimal" threshold toward flagging nearly
   everyone. Real false-positive cost includes churn/trust erosion, not
   just a support ticket. We test three FP cost assumptions side by side
   ($8 support-only, $50 moderate churn-adjusted, $150 high churn-adjusted,
   roughly the same order of magnitude as an average refund) so the
   sensitivity itself becomes part of the honest story, rather than
   presenting one number as if it were certain.

We also report a simple operational-capacity view: at each threshold, what
% of all returns get flagged for review? A business can't review 100% of
returns manually regardless of dollar cost -- this matters independently.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from xgboost import XGBClassifier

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
FP_COST_SCENARIOS = {"low_support_only": 8.0, "moderate_churn_adjusted": 50.0, "high_churn_adjusted": 150.0}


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

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    model = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, enable_categorical=True,
        tree_method="hist", eval_metric="aucpr", random_state=42,
    )
    model.fit(X_train, y_train)
    test_probs = model.predict_proba(X_test)[:, 1]

    refund_amounts = test_df["refund_amount_requested_usd"].values
    y_true = y_test.values
    n_total = len(y_true)

    thresholds = np.concatenate([
        np.arange(0.01, 0.10, 0.01),
        np.arange(0.10, 0.95, 0.05),
    ])

    all_results = []
    for threshold in thresholds:
        preds = (test_probs >= threshold).astype(int)
        tp = ((preds == 1) & (y_true == 1))
        fp = ((preds == 1) & (y_true == 0))
        fn = ((preds == 0) & (y_true == 1))

        precision = tp.sum() / max((preds == 1).sum(), 1)
        recall = tp.sum() / max(y_true.sum(), 1)
        fn_dollar_lost = refund_amounts[fn].sum()
        fp_count = fp.sum()
        pct_flagged = preds.sum() / n_total * 100

        row = {
            "threshold": round(float(threshold), 3), "precision": precision, "recall": recall,
            "fn_dollar_lost": fn_dollar_lost, "fp_count": fp_count, "pct_of_returns_flagged": pct_flagged,
        }
        for scenario_name, fp_cost in FP_COST_SCENARIOS.items():
            row[f"total_cost_{scenario_name}"] = fn_dollar_lost + fp_count * fp_cost
        all_results.append(row)

    results_df = pd.DataFrame(all_results)

    print(f"{'thresh':>7} | {'prec':>6} | {'recall':>6} | {'%flagged':>8} | "
          f"{'cost_low($8)':>13} | {'cost_mod($50)':>14} | {'cost_high($150)':>16}")
    for _, r in results_df.iterrows():
        print(f"{r['threshold']:7.3f} | {r['precision']:6.3f} | {r['recall']:6.3f} | "
              f"{r['pct_of_returns_flagged']:7.1f}% | ${r['total_cost_low_support_only']:12,.0f} | "
              f"${r['total_cost_moderate_churn_adjusted']:13,.0f} | ${r['total_cost_high_churn_adjusted']:15,.0f}")

    print("\nBest threshold per cost scenario:")
    for scenario_name in FP_COST_SCENARIOS:
        col = f"total_cost_{scenario_name}"
        best = results_df.loc[results_df[col].idxmin()]
        print(f"  {scenario_name} (${FP_COST_SCENARIOS[scenario_name]}/FP): "
              f"threshold={best['threshold']:.3f}, precision={best['precision']:.3f}, "
              f"recall={best['recall']:.3f}, %flagged={best['pct_of_returns_flagged']:.1f}%, "
              f"total_cost=${best[col]:,.0f}")

    results_df.to_csv("evaluation/cost_sensitivity.csv", index=False)
    print("\nSaved full sensitivity table to evaluation/cost_sensitivity.csv")


if __name__ == "__main__":
    main()
