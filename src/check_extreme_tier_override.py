"""
check_extreme_tier_override.py

Quantifies how often the Extreme-tier override actually matters: how many
test-set transactions land at Extreme confidence (>=0.60) AND get predicted
as something other than Fraudulent Return. Before the fix, all of these
were getting the blanket "immediate block" action; after the fix, only
Fraudulent Return predictions do.
"""

import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_pipeline import train_models, score_transaction, TEST_PATH


def main():
    stage1, stage2, encoder, explainer, feature_cols, training_defaults = train_models()
    test_df = pd.read_csv(TEST_PATH, parse_dates=["order_date", "return_date"])

    extreme_non_fraud = 0
    extreme_fraud = 0
    extreme_total = 0

    for _, row in test_df.iterrows():
        result = score_transaction(row, stage1, stage2, encoder, explainer, feature_cols, training_defaults)
        if result["risk_tier"] == "Extreme":
            extreme_total += 1
            if result["predicted_abuse_type"] == "Fraudulent Return":
                extreme_fraud += 1
            else:
                extreme_non_fraud += 1

    print(f"Total Extreme-tier transactions in test set: {extreme_total:,}")
    print(f"  -> predicted Fraudulent Return (override still applies): {extreme_fraud:,}")
    print(f"  -> predicted Policy Abuser or Wardrobing (fix changes their action): {extreme_non_fraud:,}")
    print(f"\n{extreme_non_fraud:,} transactions would have gotten the wrong "
          f"(too harsh) action before this fix.")


if __name__ == "__main__":
    main()
