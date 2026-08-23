"""
tests/test_api.py

Smoke tests for the FastAPI wrapper -- confirms the API starts up
correctly (lifespan/model training runs), responds to /health, and
produces a valid scoring response from /score, including the
failure-recovery path via a request with a field omitted.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from fastapi.testclient import TestClient
from api import app

EXAMPLE_TRANSACTION = {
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


def test_health_check():
    # TestClient as a context manager triggers FastAPI's lifespan events
    # (model training) the same way a real server startup would.
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["models_loaded"] is True


def test_score_endpoint_returns_valid_decision():
    with TestClient(app) as client:
        response = client.post("/score", json=EXAMPLE_TRANSACTION)
        assert response.status_code == 200
        result = response.json()
        assert result["decision"] in ("flagged", "approved")
        assert "risk_tier" in result
        assert "stage1_probability" in result
        assert "top_features" in result


def test_score_endpoint_handles_missing_field():
    incomplete_transaction = {k: v for k, v in EXAMPLE_TRANSACTION.items() if k != "product_category"}
    with TestClient(app) as client:
        response = client.post("/score", json=incomplete_transaction)
        assert response.status_code == 200
        result = response.json()
        assert any("missing_value_imputed:product_category" in fb for fb in result["fallbacks_triggered"])
        assert result["decision"] in ("flagged", "approved")
