"""
verify_stage2_simplicity.py

Confirms (rather than just asserts from feature importances) whether
wishlist_to_cart_time_hrs + days_to_return alone are enough to explain
Stage 2's near-perfect accuracy. If a trivial shallow tree on just these
two features matches the full 26-feature XGBoost model, that's strong
evidence the synthetic abuse_type label was generated via a simple rule
over these two columns -- worth disclosing plainly in the README as a
property of the dataset's construction, not something we can or should
"fix" by removing genuinely meaningful behavioral features.
"""

import pandas as pd
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
TWO_FEATURES = ["wishlist_to_cart_time_hrs", "days_to_return"]


def main():
    train_df = pd.read_csv(TRAIN_PATH, parse_dates=["order_date", "return_date"])
    test_df = pd.read_csv(TEST_PATH, parse_dates=["order_date", "return_date"])

    train_abuse = train_df[train_df["abuse_label"] != 0].copy()
    test_abuse = test_df[test_df["abuse_label"] != 0].copy()

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train_abuse["abuse_type"])
    y_test = encoder.transform(test_abuse["abuse_type"])

    X_train = train_abuse[TWO_FEATURES]
    X_test = test_abuse[TWO_FEATURES]

    tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree.fit(X_train, y_train)
    preds = tree.predict(X_test)

    print(f"Accuracy using ONLY {TWO_FEATURES}: {accuracy_score(y_test, preds):.4f}")
    print(f"(Full 26-feature XGBoost model got 0.9975 -- comparing against that)\n")
    print(classification_report(encoder.inverse_transform(y_test), encoder.inverse_transform(preds)))

    print("Learned decision rule (depth-3 tree, human-readable):")
    print(export_text(tree, feature_names=TWO_FEATURES,
                       class_names=[str(c) for c in encoder.classes_]))


if __name__ == "__main__":
    main()
