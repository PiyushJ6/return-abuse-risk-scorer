"""
prepare_features_and_split.py

Step 2 of the Return & Abuse Risk Scorer pipeline.

- Defines the two-stage target: a binary gate (abuse vs legitimate) and a
  multiclass routing label (Policy Abuser / Fraudulent Return / Wardrobing)
  for the flagged subset.
- Performs a TIME-BASED split on order_date (not random) so evaluation
  reflects a real deployment: train on earlier orders, test on later ones.
- Runs a sanity check on total_returns_lifetime / return_rate_pct to see
  whether they look suspiciously predictive on their own (a signal of
  potential leakage) before we trust them in the model.
"""

import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path("data/ecommerce_return_abuse.csv")
OUTPUT_DIR = Path("data/processed")
TEST_FRACTION = 0.2  # most recent 20% of orders by date held out


def leakage_check(df: pd.DataFrame):
    """
    Quick single-feature AUC check: if total_returns_lifetime or
    return_rate_pct ALONE nearly perfectly separates abuse vs legitimate,
    that's a red flag worth disclosing rather than a free win to celebrate.
    """
    from sklearn.metrics import roc_auc_score

    y = (df["abuse_label"] != 0).astype(int)
    print("Single-feature AUC sanity check (looking for suspiciously high values):")
    for col in ["total_returns_lifetime", "return_rate_pct", "previous_dispute_count",
                "multiple_accounts_flag", "refund_to_different_account"]:
        try:
            auc = roc_auc_score(y, df[col])
        except Exception:
            auc = None
        print(f"  {col}: AUC = {auc:.4f}" if auc else f"  {col}: could not compute")
    print("(AUC > ~0.95 from a single column alone would be worth investigating "
          "for leakage before trusting downstream results. 0.6-0.85 range for a "
          "single strong behavioral feature is normal and fine.)")


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["order_date", "return_date"])

    # Two-stage targets
    df["is_abuse"] = (df["abuse_label"] != 0).astype(int)  # Stage 1 target
    # Stage 2 target only meaningful for rows that ARE abuse; keep as-is for now,
    # we'll filter to abuse rows when training the routing model later.

    leakage_check(df)

    # Time-based split
    df = df.sort_values("order_date").reset_index(drop=True)
    split_idx = int(len(df) * (1 - TEST_FRACTION))
    split_date = df.iloc[split_idx]["order_date"]

    train_df = df[df["order_date"] < split_date].copy()
    test_df = df[df["order_date"] >= split_date].copy()

    print(f"\nSplit date: {split_date.date()}")
    print(f"Train: {len(train_df):,} rows ({train_df['order_date'].min().date()} to "
          f"{train_df['order_date'].max().date()})")
    print(f"Test:  {len(test_df):,} rows ({test_df['order_date'].min().date()} to "
          f"{test_df['order_date'].max().date()})")

    print(f"\nTrain abuse rate: {train_df['is_abuse'].mean() * 100:.2f}%")
    print(f"Test abuse rate:  {test_df['is_abuse'].mean() * 100:.2f}%")
    print("(These should be reasonably close -- a big gap would mean abuse patterns "
          "are drifting over time, which is fine but worth noting in the README.)")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)
    print(f"\nSaved train/test splits to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
