"""
train_stage2_routing_model.py

Step 6: Stage 2 routing model.

Stage 1 answers "is this abuse or not." Stage 2 answers "if it's abuse,
which KIND, so we can take the right action" -- rather than one blanket
"blocked" outcome for every flagged case. Trained ONLY on confirmed abuse
rows (Policy Abuser / Fraudulent Return / Wardrobing), using the same
time-based train/test split as Stage 1, so there's no leakage between
splits here either.

Mapped remediation actions per class (for the README/demo, not the model
itself):
- Fraudulent Return -> hold refund, require photo evidence + escalate to
  manual review
- Policy Abuser -> approve this return, but flag account for a return-limit
  policy going forward
- Wardrobing -> approve return, but reduce refund to account for wear/use,
  or deny if item shows use
"""

import pandas as pd
import numpy as np
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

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

REMEDIATION_ACTIONS = {
    "Fraudulent Return": "Hold refund; require photo evidence; escalate to manual review",
    "Policy Abuser": "Approve return; flag account for return-limit policy",
    "Wardrobing": "Approve return at reduced refund if item shows use, else deny",
}


def prepare_X_y(df: pd.DataFrame):
    y = df["abuse_type"]
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype("category")
    return X, y


def main():
    train_df = pd.read_csv(TRAIN_PATH, parse_dates=["order_date", "return_date"])
    test_df = pd.read_csv(TEST_PATH, parse_dates=["order_date", "return_date"])

    # Only confirmed abuse rows -- Stage 2 is a routing model for already-flagged cases
    train_abuse = train_df[train_df["abuse_label"] != 0].copy()
    test_abuse = test_df[test_df["abuse_label"] != 0].copy()

    print(f"Stage 2 training rows (confirmed abuse only): {len(train_abuse):,}")
    print(f"Stage 2 test rows (confirmed abuse only): {len(test_abuse):,}")
    print(f"\nTrain class balance:\n{train_abuse['abuse_type'].value_counts()}")

    X_train, y_train_raw = prepare_X_y(train_abuse)
    X_test, y_test_raw = prepare_X_y(test_abuse)

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(y_train_raw)
    y_test = encoder.transform(y_test_raw)

    model = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        enable_categorical=True, tree_method="hist",
        objective="multi:softprob", num_class=len(encoder.classes_),
        eval_metric="mlogloss", random_state=42,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    pred_labels = encoder.inverse_transform(preds)
    true_labels = encoder.inverse_transform(y_test)

    print("\nClassification report (Stage 2, held-out):")
    print(classification_report(true_labels, pred_labels))

    print("Confusion matrix (rows=true, cols=predicted), classes:", list(encoder.classes_))
    print(confusion_matrix(true_labels, pred_labels, labels=list(encoder.classes_)))

    importances = pd.Series(model.feature_importances_, index=X_train.columns)
    print("\nTop 10 features driving routing decisions:")
    print(importances.sort_values(ascending=False).head(10).to_string())

    model.save_model("evaluation/stage2_model.json")
    import json
    with open("evaluation/label_encoder_classes.json", "w") as f:
        json.dump(list(encoder.classes_), f)
    with open("evaluation/remediation_actions.json", "w") as f:
        json.dump(REMEDIATION_ACTIONS, f, indent=2)
    print("\nSaved Stage 2 model, label encoder classes, and remediation action mapping to evaluation/")


if __name__ == "__main__":
    main()
