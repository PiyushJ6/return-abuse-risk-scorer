# Return & Abuse Risk Scorer

**Razorpay AI Buildathon — AI Risk Manager track**

## Problem

Merchants don't just lose money to outright fraud — a lot of it leaks out slowly through return abuse: policy abusers, fraudulent return claims, wardrobing (buy it, use it, return it). This scores a return at the point it's requested for probability and type of abuse, so a merchant can decide automatically whether to approve, hold, or escalate it.

## Why now

Returns don't show up on a fraud dashboard the way a big attack does — there's no single loss event, just thousands of small ones. As payment platforms push more automated refund/dispute tooling to merchants, that risk call needs to happen when the return is requested, not after the loss is already booked.

## What it does

Two stages:
1. **Stage 1 (gate).** Scores every return for probability of abuse using 26 behavioral/transactional/shipping features. Threshold is 0.40 — picked from an actual cost analysis, not a default (see below).
2. **Stage 2 (routing).** Anything Stage 1 flags gets classified into *which kind* of abuse (Policy Abuser / Fraudulent Return / Wardrobing), which drives a different remediation action instead of one blanket "blocked."

Every decision gets logged: input → features → probability → threshold → decision → SHAP explanation (or fallback) → action.

## Architecture

```mermaid
flowchart TD
    A[Return request] --> B["Streamlit demo<br>(app/streamlit_app.py)"]
    A --> C["FastAPI /score<br>(app/api.py)"]
    B --> D["score_transaction()<br>src/audit_pipeline.py<br>— one shared implementation"]
    C --> D
    D --> E["Stage 1: Gate<br>XGBoost, 26 features, threshold 0.40<br>(2 features removed after leakage audit)"]
    E --> F["Risk Tier<br>Low / Moderate / High / Extreme<br>boundaries = cost-sensitivity sweep"]
    F --> G["SHAP explanation<br>ALWAYS runs, flagged or not<br>(fallback if it fails)<br>— explanation only, never decides the action"]
    F -->|"not flagged (Low / Moderate)"| I["Recommended action<br>auto-approve / approve+monitor /<br>hold+evidence / flag account /<br>reduced refund / immediate block"]
    F -->|"flagged (High / Extreme)"| H["Stage 2: Router<br>Policy Abuser / Fraudulent Return / Wardrobing"]
    H --> I
    G --> K["Audit log (JSON)<br>every decision logged either way"]
    H --> K
    I --> K
```

Extreme-tier "immediate block" only applies to Fraudulent Return predictions, not the other two types — more on why under Risk tiers below.

## Getting started

```bash
pip install -r requirements.txt
pytest tests/ -v                          # 7 tests, failure-recovery + API

streamlit run app/streamlit_app.py        # interactive demo
# or
python -m uvicorn app.api:app --reload    # API, docs at /docs
```

Nothing needs pre-training — `train_models()` in `audit_pipeline.py` fits both stages fresh at startup off `data/processed/train.csv` / `test.csv`, already in the repo.

Folder layout, briefly:
- `src/audit_pipeline.py` is the actual production logic
- `src/audit_trail_investigation/` holds earlier, now-superseded versions of the pipeline (pre-leakage-fix, pre-cost-sensitivity) — kept around because they document how I got to the final version, not because they're used anywhere
- everything else in `src/` is one analysis script per README section below
- `app/` has both live surfaces (Streamlit + FastAPI), both hitting the same scoring function
- `tests/` runs in CI on every push
- `evaluation/` has the audit log sample, cost tables, and encoder/action mappings

## Data

Kaggle's "E-Commerce Return Abuse Detection Dataset" (sarveshchhetri) — 60k return transactions, 35 features, labeled Legitimate / Policy Abuser / Fraudulent Return / Wardrobing. It's synthetic, not real transaction logs.

I didn't start here, actually — first attempt was a fraud-*spike* detector on real card-transaction data (Kaggle ULB, then Sparkov). Turned out neither dataset had genuine merchant-level fraud spikes — checked the max same-day fraud co-occurrence across the whole 731-day window and it was 2 events. Rather than build a detector for something I couldn't show existed in the data, I switched to this dataset instead, since its labels line up directly with two of the brief's own example directions (return-risk scorer, abuse-ring sentinel).

Split is time-based on `order_date` — train through 2023-07-13, test from 2023-07-14 to 2023-12-02 — not random, so the eval reflects training on the past and testing on the future.

## Feature audit

Ran a few rounds of checking before trusting any of the metrics below:

- `total_returns_lifetime` and `return_rate_pct` hit single-feature AUC of 0.9463 and 0.9996 — basically solved the problem alone, which usually means a feature is quietly encoding the label (these two likely count the current return event in the "lifetime" stats). Dropped both.
- `customer_support_contacts` looked fine until those two were removed, then it jumped to 54% of feature importance. Checked its standalone AUC: 0.9585. Same story. Dropped.
- `previous_dispute_count` (AUC 0.8351) stayed — that's a believable range, and "past disputes predict future risk" is how real credit/fraud systems work anyway.
- Stage 2 hit 99.75% accuracy, which is suspiciously clean for a 3-way classification. Traced it to two features — a depth-3 tree using just `wishlist_to_cart_time_hrs` and `days_to_return` gets 99.06% on its own. Concluded this is the synthetic label generator being simple/deterministic rather than leakage — real deployment would be noisier. Kept the features, documented the rule:

```
wishlist_to_cart_time_hrs ≤ 5.05, days_to_return ≤ 5.50            → Fraudulent Return
wishlist_to_cart_time_hrs ≤ 5.05, 5.50 < days_to_return ≤ 24.50     → Policy Abuser
wishlist_to_cart_time_hrs ≤ 5.05, days_to_return > 24.50            → Wardrobing
wishlist_to_cart_time_hrs > 5.05                                    → Policy Abuser
```

## Metrics (held-out test, post-audit)

| Metric | Value |
|---|---|
| ROC-AUC | 0.9970 |
| PR-AUC | 0.9948 |
| Precision @ 0.40 | 0.970 |
| Recall @ 0.40 | 0.968 |
| % of returns flagged | 30.0% |

Worth saying directly: this level of performance is a synthetic-data thing, not a real-world deployment claim. Real return-abuse data would be noisier.

## False-positive cost

Picked the threshold from an actual cost model instead of eyeballing a PR curve — used `refund_amount_requested_usd` for missed-abuse cost, then swept three FP-cost assumptions:

| FP cost | Optimal threshold | Precision | Recall | % flagged |
|---|---|---|---|---|
| $8 (support ticket) | 0.10 | 0.820 | 0.992 | 36.4% |
| $50 (moderate, chosen) | **0.40** | 0.970 | 0.968 | 30.0% |
| $150 (high) | 0.60 | 0.989 | 0.957 | 29.1% |

$50 felt like the defensible middle — cheap enough to not be paranoid, expensive enough to account for churn/trust cost beyond just a support ticket.

## Why XGBoost and not something simpler

Didn't want to assume the complexity was earning its keep — logistic regression on the same features gets PR-AUC 0.9842 vs. XGBoost's 0.9948, which looks like a rounding error (1.1% relative). But that's averaged over every threshold, and only one threshold actually gets used. At 0.40: XGBoost gives 108 false positives and $13,419 in missed abuse; logistic regression gives 389 FPs and $19,337 missed. Total cost $18,819 vs. $38,787 — XGBoost saves ~$20k (51.5%) at the operating point that matters, even though the aggregate metric made the two models look nearly identical.

## Calibration

Checked whether the probabilities mean what the cost analysis assumes they mean. Brier score 0.014 (good), 9 of 10 deciles well-calibrated. One exception: the 0.064–0.399 band (Moderate tier) is about 2x overconfident — says ~15%, actual rate is ~8%. Doesn't touch the threshold/cost numbers above since those came from real outcomes, not from trusting the score literally — but it's why the demo labels that tier's number "risk score" instead of "probability."

## Explainability

`ORD2028275`, flagged at 100% confidence, actually labeled Fraudulent Return. Top drivers: no valid tracking number on the return, refund routed to a different account than the original payment, and a 0.7-hour wishlist-to-cart time (too fast to be organic browsing).

## Failure recovery

Tested this rather than trusting the try/except blocks looked right:
- missing numeric feature → training-median imputation, logged
- missing categorical feature → training-mode imputation, logged
- SHAP failure → falls back to global feature importance, logged, decision still gets made

Found a real bug doing this — an earlier version imputed missing categoricals with a hardcoded `"unknown"` string, which crashed XGBoost outright (it checks categorical inputs against exactly what it saw in training). Fixed with per-column training stats instead.

## Risk tiers

Added four tiers (Low/Moderate/High/Extreme) on top of the flag decision, boundaries taken straight from the cost-sensitivity sweep above. Originally the Extreme tier overrode Stage 2's action with a blanket "escalate to fraud team" for any abuse type at that confidence — which doesn't make sense, since confidence that something *is* abuse and how severe that abuse *is* aren't the same thing. Checked how often it mattered instead of assuming it was rare: 2,289 of 3,508 Extreme-tier cases (65%) were Policy Abuser or Wardrobing, not fraud, and would've gotten an overly harsh action. Fixed by only applying the override when the predicted type is actually Fraudulent Return.

## Defense-only

Detects, scores, and routes — doesn't generate fraudulent transactions, simulate attacks, or expose anything that could be used to reverse-engineer the detection thresholds. Every output here is advisory; nothing in this pipeline moves money on its own.

## Limitations

- Synthetic data, so real deployment would look noisier than this. On drift specifically — checked rather than assumed: precision/recall stayed within 0.02 across all six months of the test period, no real degradation. That's a real finding, but it's a 5-month synthetic window, so it doesn't rule out drift over years of real, adversarially-adapting behavior.
- No cross-merchant network view — a "ring" of abusers spanning multiple accounts wouldn't get caught here, since Stage 2 is single-account.
- Cost model uses one flat FP-cost number per scenario; a real system would probably want per-segment costs (a Platinum customer's churn cost isn't a first-time buyer's).
