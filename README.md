# Return & Abuse Risk Scorer

**Razorpay AI Buildathon — AI Risk Manager track**

## Problem

Merchants lose money not just to outright fraud, but to return and refund abuse — customers who exploit return policies, submit fraudulent return claims, or "wardrobe" (buy, use, return). This scores a return at the point of request for probability and type of abuse, so a merchant can decide — automatically — whether to approve, hold, or escalate it.

## Why now

Returns quietly erode merchant margin in a way fraud dashboards don't usually surface — no single large loss event, just a steady leak across thousands of small ones. As payment platforms extend more automated refund and dispute tooling to merchants, the risk decision needs to happen at return-request time, not after the loss is already booked.

## What it does

Two-stage pipeline:
1. **Stage 1 — binary gate.** Scores every return request for probability of abuse (Legitimate vs. Abuse), using 26 behavioral, transactional, and shipping/logistics features. Threshold set at 0.40, chosen via an explicit false-positive cost analysis (below), not by default.
2. **Stage 2 — routing.** For anything Stage 1 flags, a second model classifies *which kind* of abuse (Policy Abuser / Fraudulent Return / Wardrobing) and recommends a specific remediation action, rather than one blanket "blocked" outcome.

Every decision is logged as a structured audit record: input → features used → probability → threshold → decision → SHAP explanation (or documented fallback) → routed action.

## Architecture

```
                    Return request
                          │
              ┌───────────┴───────────┐
              ▼                       ▼
      Streamlit demo            FastAPI /score
      (app/streamlit_app.py)    (app/api.py)
              │                       │
              └───────────┬───────────┘
                           ▼
              (both call the SAME score_transaction
               function in src/audit_pipeline.py —
               one scoring implementation, not two
               that could silently drift apart)
                           │
                           ▼
                ┌─────────────────┐
                │  Stage 1: Gate   │  XGBoost, 26 features, threshold 0.40
                │  (abuse y/n)     │  (2 features removed after leakage audit)
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │   Risk Tier      │  Low / Moderate / High / Extreme
                │  (enrichment)    │  boundaries = cost-sensitivity sweep
                └────────┬────────┘
                         │ if flagged (High/Extreme)
                         ▼
                ┌─────────────────┐
                │ Stage 2: Router  │  XGBoost multiclass, confirmed-abuse-only
                │ (which type)     │  Policy Abuser / Fraudulent Return / Wardrobing
                └────────┬────────┘
                         │
                         ▼
      ┌─────────────────┐      ┌──────────────────┐
      │ SHAP explanation │─────▶│  Audit log (JSON) │
      │ (fallback if it   │      │  every decision   │
      │  fails)          │      │  logged either way │
      └─────────────────┘      └──────────────────┘
                         │
                         ▼
                  Recommended action
              (hold+evidence / flag account /
               reduced refund / immediate block
               — Extreme-tier block scoped to
               Fraudulent Return only, see below)
```

## Getting started

```bash
pip install -r requirements.txt

# Run the automated test suite (7 tests: failure-recovery + API smoke tests)
pytest tests/ -v

# Launch the interactive demo
streamlit run app/streamlit_app.py

# Or launch the API (models train once at startup, ~5-10 seconds)
python -m uvicorn app.api:app --reload
# then open http://127.0.0.1:8000/docs for interactive Swagger UI
```

No separate training step is needed — `train_models()` in `src/audit_pipeline.py` trains both Stage 1 and Stage 2 fresh at startup for both the Streamlit app and the API, using `data/processed/train.csv` / `test.csv` (already included in this repo).

**Project structure:**
- `src/audit_pipeline.py` — the current, production scoring logic (Stage 1 → Risk Tier → Stage 2 → SHAP → audit log)
- `src/audit_trail_investigation/` — earlier versions of the pipeline kept intentionally, documenting the leakage-audit process (Round 1 pre-fix, Round 2 pre-fix, the single-scenario cost pass before it became the full sensitivity sweep) — not part of the current system, kept as evidence of the investigation
- `src/*.py` (remaining) — the individual analysis scripts behind each README section: data validation, feature/split prep, cost sensitivity, calibration, baseline comparison, temporal drift, Stage 2 simplicity verification
- `app/streamlit_app.py`, `app/api.py` — the two live surfaces, both calling the same `score_transaction`
- `tests/` — pytest suite: failure-recovery tests plus API smoke tests, run automatically on every push via `.github/workflows/ci.yml`
- `evaluation/` — audit log sample, cost-sensitivity results, Stage 2 label encoder classes, remediation action mapping

## Engineering & testing

Beyond the model itself:
- **FastAPI endpoint** (`app/api.py`) — a real HTTP surface (`POST /score`, `GET /health`), not just a notebook or demo UI. Calls the identical `score_transaction` function the Streamlit app uses, so there's one scoring implementation behind both surfaces.
- **Automated test suite** (`tests/`) — 7 pytest tests covering failure recovery (missing numeric/categorical/multiple fields), a regression test guarding the Extreme-tier fix specifically, and API smoke tests including the failure-recovery path through the HTTP layer itself.
- **CI** (`.github/workflows/ci.yml`) — runs the full test suite on every push, so "it works" means "it works in a clean environment," not just "it worked on one machine."

## Data

**Kaggle: "E-Commerce Return Abuse Detection Dataset"** (sarveshchhetri) — 60,000 return transactions, 35 features, labeled Legitimate / Policy Abuser / Fraudulent Return / Wardrobing.

This is synthetic, not real transaction logs — stated plainly, not glossed over. We chose it after first attempting a "fraud-spike detector" on real card-transaction data (Kaggle ULB and Sparkov datasets) and finding, empirically, that neither contained genuine merchant-level fraud spikes (maximum same-day fraud co-occurrence across 731 days: 2 events). Rather than build a detector for a phenomenon we couldn't demonstrate existed in the data, we pivoted to a dataset whose labels map directly onto the brief's own named example directions (return-risk scorer, abuse-ring sentinel).

**Split:** time-based on `order_date` (train: 2022-01-01 to 2023-07-13, test: 2023-07-14 to 2023-12-02) — not random — so evaluation reflects a real deployment: train on the past, test on the future.

## Data quality audit (disclosed, not hidden)

We ran a multi-round feature audit before trusting any metric:

- `total_returns_lifetime` and `return_rate_pct` showed single-feature AUC of 0.9463 and 0.9996 respectively — near-total separation from one column alone, indicating these aggregate features likely encoded the very outcome being predicted (a known artifact in synthetic behavioral data, where lifetime stats are generated including the current event). **Removed.**
- `customer_support_contacts` showed single-feature AUC of 0.9585 after the first round — same pattern. **Removed.**
- `previous_dispute_count` (AUC 0.8351) was kept — a real, non-circular predictor consistent with how fraud/credit-risk systems work in practice.
- Stage 2's near-perfect accuracy (99.75%) was investigated separately: a shallow depth-3 decision tree using only `wishlist_to_cart_time_hrs` and `days_to_return` achieves 99.06% accuracy on its own. We concluded this reflects a near-deterministic synthetic label-generation rule (readable rule below), not leakage — the features are genuinely diagnostic of abuse type, but a real-world deployment would see far noisier separation and would need ongoing recalibration.

Learned Stage 2 rule (for reference):
```
wishlist_to_cart_time_hrs ≤ 5.05 AND days_to_return ≤ 5.50   → Fraudulent Return
wishlist_to_cart_time_hrs ≤ 5.05 AND 5.50 < days_to_return ≤ 24.50 → Policy Abuser
wishlist_to_cart_time_hrs ≤ 5.05 AND days_to_return > 24.50  → Wardrobing
wishlist_to_cart_time_hrs > 5.05                              → Policy Abuser
```

## Metrics (held-out test set, after the leakage audit)

| Metric | Value |
|---|---|
| ROC-AUC | 0.9970 |
| PR-AUC | 0.9948 |
| Precision @ threshold 0.40 | 0.970 |
| Recall @ threshold 0.40 | 0.968 |
| % of returns flagged @ 0.40 | 30.0% |

**We disclose plainly:** this performance level is a known characteristic of clean synthetic data, not a claim about real-world deployment performance. Real return-abuse data would show meaningfully noisier separation.

## False-positive cost analysis

Rather than pick a threshold by eyeballing precision/recall, we built a cost model using real dollar figures from the dataset (`refund_amount_requested_usd` for missed-abuse cost) and tested sensitivity across three false-positive cost assumptions (support-ticket-only, moderate churn-adjusted, high churn-adjusted):

| FP cost assumption | Optimal threshold | Precision | Recall | % flagged |
|---|---|---|---|---|
| $8 (support ticket only) | 0.10 | 0.820 | 0.992 | 36.4% |
| $50 (moderate, churn-adjusted) | **0.40 (chosen)** | 0.970 | 0.968 | 30.0% |
| $150 (high, churn-adjusted) | 0.60 | 0.989 | 0.957 | 29.1% |

The right threshold isn't a fixed property of the model — it's a business decision about how much a wrongly-flagged legitimate customer actually costs. We chose $50 as a defensible middle ground and disclosed the other two as bounds.

## Why XGBoost, not something simpler

We didn't assume complexity was justified — we tested it, the same way we tested Stage 2's apparent complexity (and found it wasn't needed there). A logistic regression baseline on the same features gets close in aggregate terms (PR-AUC 0.9842 vs. XGBoost's 0.9948, a 1.1% relative gap). But aggregate curve metrics average over every possible threshold, and we only operate at one. At our actual production threshold (0.40), using the same cost model as above: XGBoost produces 108 false positives and $13,419 in missed-abuse cost; logistic regression produces 389 false positives and $19,337 in missed-abuse cost. **Total cost: $18,819 (XGBoost) vs. $38,787 (logistic regression) — XGBoost saves $19,967 (51.5%) on this test period alone.** The aggregate metric understated a real, dollar-quantifiable difference at the point that actually matters for deployment.

## Probability calibration

We checked whether Stage 1's predicted probabilities are trustworthy as actual rates, not just useful for ranking — the entire cost-sensitivity analysis above assumes this. Brier score: 0.0140 (excellent; 0 is perfect). 9 of 10 probability deciles are well-calibrated (gap under 0.03). One exception: the 0.064–0.399 range (the "Moderate" risk tier) is overconfident — mean predicted probability 0.151 vs. actual observed rate 0.081, roughly 2x too high. This does not affect the threshold or cost-dollar figures above, which were computed from actual observed outcomes at each threshold rather than from trusting the raw score as a literal rate. It does mean the specific percentage shown for Moderate-tier transactions in the demo shouldn't be read as a calibrated probability — the UI describes it as a "risk score" rather than "probability" for that reason.

## Explainability example

Order `ORD2028275`, flagged with 100% model confidence, true label "Fraudulent Return":
- No valid tracking number on the return (strongest signal)
- Refund requested to a different account than the original payment
- Wishlist-to-cart time of 0.7 hours — unusually fast, suggesting a planned purchase rather than organic interest

## Failure recovery

The pipeline is tested, not just written defensively:
- Missing numeric feature → imputed with training-set median, logged
- Missing categorical feature → imputed with training-set mode, logged
- SHAP explanation failure → falls back to global feature importance, logged, never blocks the underlying decision

An earlier version used a hardcoded `"unknown"` placeholder for missing categoricals, which crashed at inference (XGBoost validates categorical inputs against training-seen categories). Caught by a dedicated failure-recovery test suite before submission, fixed by using per-column training statistics instead.

## Risk tiers — a design bug caught by checking real numbers, not just logic

On top of the binary flagged/approved decision, we added four risk tiers (Low/Moderate/High/Extreme), with boundaries pulled directly from the cost-sensitivity sweep above rather than chosen arbitrarily. The Extreme tier's action originally overrode Stage 2's type-specific recommendation with a blanket "immediate block, escalate to fraud team" for *any* abuse type at that confidence level.

That conflated two different things: confidence that something IS abuse, and the severity the abuse actually warrants. A high-confidence Policy Abuser or Wardrobing case is still just that — not fraud — and doesn't need fraud-team escalation. We checked how often this actually mattered on the held-out test set rather than assuming it was a rare corner case: **2,289 of 3,508 Extreme-tier transactions (65%) were Policy Abuser or Wardrobing predictions that would have received the wrong, disproportionately harsh action.** Fixed by scoping the override to `predicted_type == "Fraudulent Return"` only — Policy Abuser and Wardrobing keep their proportionate type-specific action regardless of confidence tier.

## Defense-only statement

This system detects, scores, and routes return/refund abuse. It does not generate fraudulent transactions, simulate attack patterns, or expose feature-importance internals in a way that could be used to reverse-engineer detection thresholds. All outputs are advisory flags and recommended actions for human/merchant review — nothing in this pipeline takes an autonomous financial action.

## Limitations / what's next

- Dataset is synthetic; a real deployment would likely show materially noisier separation than reported here. On concept drift specifically: we checked this empirically rather than just asserting it — precision and recall stayed within a 0.02 range across all six months of the test period (July–December 2023), showing no meaningful degradation within this window. That's a genuine finding, not a hedge, but the test window is ~5 months on synthetic data; it doesn't rule out drift over longer real-world periods or with abuse patterns that evolve in response to the model itself (adversarial adaptation, which synthetic data can't simulate)
- No cross-merchant network view (abuse rings spanning multiple merchant relationships) — Stage 2's "Policy Abuser" detection is single-account, not ring-level
- Cost model uses a single stated FP-cost assumption per scenario; a production system would want per-segment cost calibration (a Platinum customer's churn cost differs from a first-time buyer's)
