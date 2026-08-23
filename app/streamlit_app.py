"""
streamlit_app.py

Step 8: the live demo. Pick a transaction from the test set, see the full
pipeline run end-to-end: Stage 1 decision -> risk tier -> SHAP explanation
-> Stage 2 routing (if flagged) -> recommended action -> audit record.

Run with: streamlit run app/streamlit_app.py
(run from the repo root so the relative data/ and evaluation/ paths resolve)
"""

import sys
from pathlib import Path

# Allow importing from src/ when running `streamlit run app/streamlit_app.py` from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import streamlit as st
import pandas as pd
import json
from audit_pipeline import (
    train_models, score_transaction, TEST_PATH, REMEDIATION_ACTIONS,
    RISK_TIER_BOUNDARIES, TIER_BASE_ACTIONS,
)

st.set_page_config(page_title="Return & Abuse Risk Scorer", layout="wide")

# Tier -> Streamlit display function + short color-coded label.
# Order matters for the reference table further down.
TIER_DISPLAY = {
    "Low":      {"emoji": "🟢", "st_fn": "success"},
    "Moderate": {"emoji": "🟡", "st_fn": "info"},
    "High":     {"emoji": "🟠", "st_fn": "warning"},
    "Extreme":  {"emoji": "🔴", "st_fn": "error"},
}
TIER_ORDER = ["Low", "Moderate", "High", "Extreme"]


@st.cache_resource
def load_models():
    return train_models()


@st.cache_data
def load_test_data():
    return pd.read_csv(TEST_PATH, parse_dates=["order_date", "return_date"])


st.title("Return & Abuse Risk Scorer")
st.caption("Razorpay AI Buildathon — AI Risk Manager track")

with st.spinner("Loading models..."):
    stage1, stage2, encoder, explainer, feature_cols, training_defaults = load_models()
    test_df = load_test_data()

st.sidebar.header("Pick a transaction")
order_ids = test_df["order_id"].tolist()
selected_order_id = st.sidebar.selectbox("Order ID", order_ids)

# Sidebar option to inject a missing value, demonstrating failure recovery live
st.sidebar.divider()
st.sidebar.subheader("Failure-recovery demo")
simulate_missing = st.sidebar.selectbox(
    "Simulate a missing field (optional)",
    ["None"] + feature_cols,
)

row = test_df[test_df["order_id"] == selected_order_id].iloc[0].copy()
if simulate_missing != "None":
    row[simulate_missing] = None
    st.sidebar.warning(f"Simulating missing '{simulate_missing}' for this transaction.")

result = score_transaction(row, stage1, stage2, encoder, explainer, feature_cols, training_defaults)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Transaction details")
    display_cols = [
        "order_id", "product_category", "avg_order_value_usd", "refund_amount_requested_usd",
        "return_reason", "days_to_return", "customer_segment",
    ]
    st.table(row[display_cols].rename(None).to_frame(name="Value"))

with col2:
    st.subheader("Decision")

    tier = result["risk_tier"]
    tier_meta = TIER_DISPLAY[tier]
    display_fn = getattr(st, tier_meta["st_fn"])

    # "Moderate" tier's raw score is known to be overconfident (calibration
    # check found ~2x gap in this exact range) -- worded as "risk score"
    # rather than "probability" here so we're not implying calibrated-rate
    # precision we haven't verified for this tier. Other tiers checked out
    # as well-calibrated, so they keep the "probability" wording.
    metric_label = "risk score" if tier == "Moderate" else "abuse probability"

    display_fn(
        f"{tier_meta['emoji']} **{tier.upper()} RISK** — {metric_label} "
        f"{result['stage1_probability']:.1%} "
        f"(production threshold {result['stage1_threshold']:.0%})"
    )

    if result["decision"] == "flagged":
        st.markdown(f"**Predicted type:** {result['predicted_abuse_type']}")
    st.markdown(f"**Recommended action:** {result['recommended_action']}")

    if result["fallbacks_triggered"]:
        st.warning(f"Fallback(s) triggered: {', '.join(result['fallbacks_triggered'])}")

st.subheader("Why this decision — top contributing features")
if result["explanation_status"] == "ok":
    shap_df = pd.DataFrame(result["top_features"])
    st.table(shap_df)
    st.caption("Positive SHAP contribution pushes toward 'abuse'; negative pushes toward 'legitimate'.")
else:
    st.info(f"SHAP explanation unavailable ({result['explanation_status']}) — "
            f"showing global feature importance fallback instead.")
    st.table(pd.DataFrame(result["top_features"]))

with st.expander("Full audit record (JSON)"):
    st.json(result)

st.divider()

st.subheader("Risk tiers")
st.caption(
    "Boundaries are derived from the cost-sensitivity sweep (see README), "
    "not chosen arbitrarily — each one answers 'would this still be flagged "
    "under a given false-positive cost assumption?' The Moderate/High "
    "boundary (0.40) is the same locked production threshold used for the "
    "binary flagged/approved decision."
)
tier_rows = []
lower = 0.0
for boundary, tier_name in RISK_TIER_BOUNDARIES:
    upper = min(boundary, 1.0)
    action = TIER_BASE_ACTIONS.get(tier_name, "Routed via Stage 2 (see abuse-type table below)")
    tier_rows.append({
        "Tier": f"{TIER_DISPLAY[tier_name]['emoji']} {tier_name}",
        "Probability range": f"{lower:.0%}–{upper:.0%}",
        "Base action": action,
    })
    lower = upper
st.table(pd.DataFrame(tier_rows))

st.subheader("Remediation action reference (High tier, by predicted abuse type)")
st.table(pd.DataFrame(list(REMEDIATION_ACTIONS.items()), columns=["Abuse type", "Recommended action"]))
