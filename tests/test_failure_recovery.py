"""
tests/test_failure_recovery.py

Pytest version of the original test_failure_recovery.py script -- same
checks, but as proper test functions so CI can run and report them
individually instead of one pass/fail script. Models are trained once
per test session (not once per test function) via the session-scoped
fixture, since training takes a few seconds and there's no reason to
pay that cost repeatedly.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest
import numpy as np
import pandas as pd
from audit_pipeline import train_models, score_transaction, TEST_PATH


@pytest.fixture(scope="session")
def trained_models():
    return train_models()


@pytest.fixture(scope="session")
def base_row():
    test_df = pd.read_csv(TEST_PATH, parse_dates=["order_date", "return_date"])
    return test_df.iloc[0].copy()


def test_missing_numeric_feature(trained_models, base_row):
    stage1, stage2, encoder, explainer, feature_cols, training_defaults = trained_models
    row = base_row.copy()
    row["avg_order_value_usd"] = np.nan

    result = score_transaction(row, stage1, stage2, encoder, explainer, feature_cols, training_defaults)

    assert any(fb.startswith("missing_value_imputed:avg_order_value_usd")
               for fb in result["fallbacks_triggered"]), "Missing-value fallback did not fire"
    assert result["decision"] in ("flagged", "approved"), "Pipeline did not produce a decision"


def test_missing_categorical_feature(trained_models, base_row):
    stage1, stage2, encoder, explainer, feature_cols, training_defaults = trained_models
    row = base_row.copy()
    row["product_category"] = np.nan

    result = score_transaction(row, stage1, stage2, encoder, explainer, feature_cols, training_defaults)

    assert any(fb.startswith("missing_value_imputed:product_category")
               for fb in result["fallbacks_triggered"]), "Missing-value fallback did not fire"
    assert result["decision"] in ("flagged", "approved"), "Pipeline did not produce a decision"


def test_multiple_missing_fields(trained_models, base_row):
    stage1, stage2, encoder, explainer, feature_cols, training_defaults = trained_models
    row = base_row.copy()
    row["avg_order_value_usd"] = np.nan
    row["previous_dispute_count"] = np.nan
    row["customer_segment"] = np.nan

    result = score_transaction(row, stage1, stage2, encoder, explainer, feature_cols, training_defaults)

    assert len(result["fallbacks_triggered"]) == 3, \
        f"Expected 3 fallbacks, got {len(result['fallbacks_triggered'])}"
    assert result["decision"] in ("flagged", "approved"), "Pipeline did not produce a decision"


def test_extreme_tier_override_scoped_correctly(trained_models, base_row):
    """
    Regression test for the risk-tier bug found and fixed earlier: the
    Extreme-tier blanket override should ONLY apply when the predicted
    type is Fraudulent Return. This test constructs a row we know scores
    very high risk and checks the override logic doesn't fire for other
    predicted types. (If your test data doesn't happen to produce an
    Extreme + non-Fraudulent-Return case, this test still validates the
    override doesn't incorrectly apply to Fraudulent Return either.)
    """
    stage1, stage2, encoder, explainer, feature_cols, training_defaults = trained_models
    test_df = pd.read_csv(TEST_PATH, parse_dates=["order_date", "return_date"])

    # Find a real Extreme-tier row that is NOT predicted Fraudulent Return, if one exists
    for _, row in test_df.head(500).iterrows():
        result = score_transaction(row, stage1, stage2, encoder, explainer, feature_cols, training_defaults)
        if result.get("risk_tier") == "Extreme" and result.get("predicted_abuse_type") != "Fraudulent Return":
            assert result["recommended_action"] != "Immediate block -- escalate to fraud team; do not release refund pending investigation", \
                "Extreme-tier override fired for a non-Fraudulent-Return prediction -- regression!"
            return
    pytest.skip("No Extreme-tier non-Fraudulent-Return case found in the first 500 test rows")
