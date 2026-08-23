"""
load_and_inspect_returns.py

Verification step before committing to the Return & Abuse Risk Scorer
direction. We only have a two-sentence Kaggle description so far -- this
script confirms what's actually in the data before we design features
or claim anything about it in the README.

Checks:
1. Full column list and dtypes (is there real raw behavioral signal, or
   is it already pre-aggregated to the point of being too easy?)
2. Class balance for abuse_type
3. Whether any column could serve as a merchant/seller/category dimension
   (if not, we need to design and clearly disclose a synthetic one)
4. Missing values, obviously-leaky columns (anything that encodes the
   label directly, e.g. a column literally named 'is_abuser')
"""

import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/ecommerce_return_abuse.csv")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Expected {DATA_PATH}. Download from Kaggle "
            f"(sarveshchhetri/e-commerce-return-abuse-detection-dataset) "
            f"and place the CSV there."
        )

    df = pd.read_csv(DATA_PATH)

    print(f"Rows: {len(df):,} | Columns: {len(df.columns)}")
    print("\nFull column list with dtypes:")
    print(df.dtypes.to_string())

    print("\nMissing values per column (non-zero only):")
    missing = df.isnull().sum()
    print(missing[missing > 0].to_string() if missing.sum() > 0 else "None")

    target_col = "abuse_type" if "abuse_type" in df.columns else None
    if target_col is None:
        possible = [c for c in df.columns if "abuse" in c.lower() or "return" in c.lower() and "type" in c.lower()]
        print(f"\nCouldn't find 'abuse_type' column directly. Candidates: {possible}")
    else:
        print(f"\nTarget class balance ({target_col}):")
        print(df[target_col].value_counts())
        print(df[target_col].value_counts(normalize=True).round(4))

    # Look for anything that smells like a merchant/seller/category dimension
    candidate_merchant_cols = [
        c for c in df.columns
        if any(k in c.lower() for k in ["merchant", "seller", "store", "vendor", "category", "brand"])
    ]
    print(f"\nColumns that could serve as a merchant/category dimension: {candidate_merchant_cols}")
    for col in candidate_merchant_cols:
        print(f"\n  {col} -- unique values: {df[col].nunique()}")
        print(df[col].value_counts().head(10))

    print("\nFirst 5 rows:")
    print(df.head().to_string())


if __name__ == "__main__":
    main()
