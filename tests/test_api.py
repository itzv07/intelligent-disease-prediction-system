"""Integration tests for Phase 9 FastAPI backend and SQLite metadata DB."""

from __future__ import annotations

import json
from collections.abc import Generator

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.app.db.database import Base, SessionLocal
from backend.app.db.models import ModelRunMetadata
from backend.app.main import create_app


@pytest.fixture(scope="module")
def client() -> Generator[TestClient, None, None]:
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "1.0.0"


def test_symptoms_endpoint_returns_vocabulary(client: TestClient) -> None:
    resp = client.get("/api/v1/symptoms")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 131
    by_id = {item["id"]: item for item in body["symptoms"]}
    assert by_id["chest_pain"]["is_emergency_red_flag"] is True
    assert by_id["itching"]["is_emergency_red_flag"] is False


def test_predict_valid_symptoms(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/predict",
        json={"symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"], "top_k": 3},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "experimental_result"
    assert len(body["candidates"]) == 3
    assert body["candidates"][0]["disease_label"] == "Fungal infection"
    assert body["explanation"] is not None


def test_predict_emergency_symptom_withholds_classification(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/predict",
        json={"symptoms": ["chest_pain", "sweating", "vomiting"]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "emergency_notice"
    assert body["candidates"] == []
    assert body["explanation"] is None
    assert body["emergency_symptoms_detected"] == ["chest_pain"]


def test_predict_single_symptom_abstains(client: TestClient) -> None:
    resp = client.post("/api/v1/predict", json={"symptoms": ["itching"]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "abstained"
    assert body["message"] == "unable to provide a reliable model result"
    assert body["candidates"] == []


def test_predict_empty_list_returns_structured_422(client: TestClient) -> None:
    resp = client.post("/api/v1/predict", json={"symptoms": []})
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == "validation_error"
    assert "disclaimer" in body


def test_model_info_exposes_metrics_without_internal_paths(client: TestClient) -> None:
    resp = client.get("/api/v1/model-info")
    assert resp.status_code == 200
    raw_text = json.dumps(resp.json())
    assert ".joblib" not in raw_text
    assert "D:\\" not in raw_text
    body = resp.json()
    assert body["model_name"] == "Random Forest"
    assert body["n_classes"] == 41
    assert body["vocabulary_size"] == 131
    assert len(body["global_shap_importance"]) > 0


def test_cors_allows_local_frontend_and_blocks_unknown_origin(client: TestClient) -> None:
    allowed = client.options(
        "/api/v1/symptoms",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

    blocked = client.options(
        "/api/v1/symptoms",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in blocked.headers


def test_sqlite_schema_contains_only_model_metadata() -> None:
    assert set(Base.metadata.tables.keys()) == {"model_run_metadata"}


def test_predict_oversized_symptom_list_returns_422(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/predict",
        json={"symptoms": [f"symptom_{i}" for i in range(31)]},
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "validation_error"


def test_sqlite_records_model_metadata_on_startup(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    with SessionLocal() as db:
        rows = db.execute(select(ModelRunMetadata)).scalars().all()
        assert len(rows) >= 1
        assert rows[0].model_name == "Random Forest"
        assert rows[0].n_classes == 41


@pytest.mark.anyio
async def test_httpx_async_client_predict_flow() -> None:
    app = create_app()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            health = await ac.get("/health")
            assert health.status_code == 200
            pred = await ac.post(
                "/api/v1/predict",
                json={"symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"]},
            )
            assert pred.status_code == 200
            assert pred.json()["status"] == "experimental_result"
