"""
api.py

A real HTTP endpoint around the scoring pipeline, not just a notebook/
Streamlit demo. Models train once at startup (not per-request) and are
reused for every call, the same pattern as the Streamlit app's
@st.cache_resource.

Run from repo root:
    pip install fastapi uvicorn
    python -m uvicorn app.api:app --reload

Then open http://127.0.0.1:8000/docs for interactive Swagger UI (FastAPI
generates this automatically from the Pydantic schema below), or POST to
http://127.0.0.1:8000/score directly.
"""

import sys
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict
from audit_pipeline import train_models, score_transaction

# Holds the trained models/artifacts, populated once at startup (see lifespan below)
_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Training models at startup...")
    stage1, stage2, encoder, explainer, feature_cols, training_defaults = train_models()
    _state["stage1"] = stage1
    _state["stage2"] = stage2
    _state["encoder"] = encoder
    _state["explainer"] = explainer
    _state["feature_cols"] = feature_cols
    _state["training_defaults"] = training_defaults
    print("Models ready.")
    yield
    _state.clear()


app = FastAPI(
    title="Return & Abuse Risk Scorer API",
    description="Razorpay AI Buildathon — AI Risk Manager track. "
                "Scores a return request for abuse probability, risk tier, "
                "predicted abuse type, and recommended action.",
    version="1.0.0",
    lifespan=lifespan,
)


class TransactionInput(BaseModel):
    """
    All fields are Optional so a field can be omitted to exercise the
    failure-recovery path (missing-value imputation) through the API
    itself, the same way the Streamlit sidebar's "simulate missing field"
    dropdown does. This is deliberate, not an oversight -- a real return
    request might genuinely be missing a field, and the API should
    degrade gracefully rather than reject the request.
    """
    order_id: Optional[str] = Field(default="api_request", description="Order identifier")
    age: Optional[int] = None
    account_age_days: Optional[int] = None
    customer_segment: Optional[str] = None
    country: Optional[str] = None
    platform: Optional[str] = None
    device_type: Optional[str] = None
    payment_method: Optional[str] = None
    product_category: Optional[str] = None
    avg_order_value_usd: Optional[float] = None
    refund_amount_requested_usd: Optional[float] = None
    is_high_value_item: Optional[int] = None
    discount_used: Optional[int] = None
    days_to_return: Optional[int] = None
    return_reason: Optional[str] = None
    total_orders_lifetime: Optional[int] = None
    item_returned_opened: Optional[int] = None
    return_packaging_intact: Optional[int] = None
    photo_evidence_provided: Optional[int] = None
    tracking_number_valid: Optional[int] = None
    shipping_carrier: Optional[str] = None
    address_change_before_delivery: Optional[int] = None
    refund_to_different_account: Optional[int] = None
    multiple_accounts_flag: Optional[int] = None
    previous_dispute_count: Optional[int] = None
    wishlist_to_cart_time_hrs: Optional[float] = None
    review_left_after_return: Optional[int] = None

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "order_id": "ORD9999999",
                "age": 34, "account_age_days": 400, "customer_segment": "Gold",
                "country": "US", "platform": "Web Browser", "device_type": "iPhone",
                "payment_method": "Credit Card", "product_category": "Electronics",
                "avg_order_value_usd": 250.0, "refund_amount_requested_usd": 240.0,
                "is_high_value_item": 1, "discount_used": 0, "days_to_return": 4,
                "return_reason": "Defective/Broken", "total_orders_lifetime": 40,
                "item_returned_opened": 1, "return_packaging_intact": 0,
                "photo_evidence_provided": 0, "tracking_number_valid": 0,
                "shipping_carrier": "FedEx", "address_change_before_delivery": 0,
                "refund_to_different_account": 1, "multiple_accounts_flag": 0,
                "previous_dispute_count": 2, "wishlist_to_cart_time_hrs": 0.9,
                "review_left_after_return": 0,
            }
        }
    )


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": "stage1" in _state}


@app.post("/score")
def score(transaction: TransactionInput):
    """
    Scores a single return request end-to-end: Stage 1 gate -> risk tier ->
    SHAP explanation (with fallback) -> Stage 2 routing (if flagged) ->
    recommended action. Returns the same structured audit record the
    Streamlit demo and audit_pipeline.py produce, so there's exactly one
    scoring implementation behind both the demo and this endpoint --
    not two versions that could silently drift apart.
    """
    row = transaction.model_dump()
    result = score_transaction(
        row,
        _state["stage1"], _state["stage2"], _state["encoder"], _state["explainer"],
        _state["feature_cols"], _state["training_defaults"],
    )
    return result


@app.get("/")
def root():
    return {
        "service": "Return & Abuse Risk Scorer",
        "docs": "/docs",
        "score_endpoint": "POST /score",
        "health_endpoint": "GET /health",
    }
