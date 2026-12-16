from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

VALID = {
    "tenure_months": 3,
    "monthly_charges": 89.4,
    "total_charges": 268.2,
    "contract_type": "month-to-month",
    "internet_service": "fiber",
    "payment_method": "electronic_check",
    "num_support_calls": 4,
    "has_tech_support": 0,
    "is_senior": 0,
    "avg_monthly_gb": 61.3,
}


@pytest.fixture(scope="module")
def client(trained_pipeline):
    from src.service import app as app_module

    with TestClient(app_module.app) as c:
        app_module.holder.model = trained_pipeline
        app_module.holder.version = "test:fixture"
        app_module.holder.source = "fixture"
        app_module.holder.canary_model = None
        app_module.holder.canary_version = "not-loaded"
        app_module.holder.canary_source = "none"
        app_module.holder.set_canary_share(0.0)
        app_module.CANARY_SHARE_GAUGE.set(0.0)
        yield c


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "test:fixture"
    assert "canary_loaded" in body
    assert "canary_share" in body


def test_ready_ok(client):
    resp = client.get("/ready")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ready"


def test_predict_returns_valid_probability(client):
    resp = client.post("/predict", json=VALID)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn"] in (0, 1)
    assert body["model_version"] == "test:fixture"
    assert body["model_variant"] == "champion"


def test_predict_with_missing_total_charges_succeeds(client):
    payload = {k: v for k, v in VALID.items() if k != "total_charges"}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    assert 0.0 <= resp.json()["churn_probability"] <= 1.0


def test_missing_required_field_returns_422(client):
    payload = {k: v for k, v in VALID.items() if k != "tenure_months"}
    assert client.post("/predict", json=payload).status_code == 422


def test_out_of_range_tenure_returns_422(client):
    assert client.post("/predict", json=dict(VALID, tenure_months=-5)).status_code == 422


def test_unknown_category_returns_422(client):
    assert client.post("/predict", json=dict(VALID, contract_type="lifetime")).status_code == 422


def test_batch_predict_returns_matching_count(client):
    payload = {"items": [VALID, dict(VALID, tenure_months=48, contract_type="two_year"), VALID]}
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 3
    assert len(body["predictions"]) == 3


def test_empty_batch_returns_422(client):
    assert client.post("/predict/batch", json={"items": []}).status_code == 422


def test_explain_returns_top_5_features(client):
    resp = client.post("/explain", json=VALID)
    assert resp.status_code == 200
    body = resp.json()
    assert body["method"] in ("linear_contribution", "global_importance")
    assert len(body["top_features"]) == 5
    contribs = [abs(item["contribution"]) for item in body["top_features"]]
    assert contribs == sorted(contribs, reverse=True)


def test_request_id_header_and_logs(client, caplog):
    with caplog.at_level(logging.INFO, logger="mlops"):
        resp = client.get("/health")
        generated_id = resp.headers.get("X-Request-ID")
        assert generated_id

        custom_id = "trace-abc-123"
        resp2 = client.post("/predict", json=VALID, headers={"X-Request-ID": custom_id})
        assert resp2.headers.get("X-Request-ID") == custom_id
    assert any(getattr(rec, "request_id", None) == custom_id for rec in caplog.records)


def test_service_returns_503_when_model_not_loaded(client):
    from src.service import app as app_module

    saved_model = app_module.holder.model
    saved_version = app_module.holder.version
    try:
        app_module.holder.model = None
        app_module.holder.version = "not-loaded"
        assert client.get("/health").json()["status"] == "degraded"
        assert client.get("/ready").status_code == 503
        assert client.get("/model/info").status_code == 503
        assert client.post("/predict", json=VALID).status_code == 503
        assert client.post("/predict/batch", json={"items": [VALID]}).status_code == 503
        assert client.post("/explain", json=VALID).status_code == 503
    finally:
        app_module.holder.model = saved_model
        app_module.holder.version = saved_version


def test_reload_endpoint_reloads_model(client, monkeypatch, trained_pipeline):
    from src.service import app as app_module

    def fake_load():
        app_module.holder.model = trained_pipeline
        app_module.holder.version = "reloaded:v2"
        app_module.holder.source = "registry"

    monkeypatch.setattr(app_module.holder, "load", fake_load)
    resp = client.post("/reload")
    assert resp.status_code == 200
    assert resp.json() == {"status": "reloaded", "source": "registry", "model_version": "reloaded:v2"}
    app_module.holder.version = "test:fixture"
    app_module.holder.source = "fixture"


def test_model_info_returns_service_and_model_metadata(client, monkeypatch):
    from src.service import app as app_module

    monkeypatch.setattr(
        app_module.holder,
        "version_details",
        lambda: {
            "source": "registry",
            "name": "churn-classifier",
            "alias": "champion",
            "version": "3",
            "created_at": "2026-12-15T12:00:00+00:00",
            "run_id": "run123",
            "git_sha": "abc1234",
        },
    )
    resp = client.get("/model/info")
    assert resp.status_code == 200
    assert resp.json() == {
        "service_version": "1.1.0",
        "source": "registry",
        "name": "churn-classifier",
        "alias": "champion",
        "version": "3",
        "created_at": "2026-12-15T12:00:00+00:00",
        "run_id": "run123",
        "git_sha": "abc1234",
    }
    assert app_module.app.version == "1.1.0"


def test_model_info_local_fallback(client, monkeypatch):
    monkeypatch.setattr("src.service.model_loader._is_tracking_reachable", lambda *_: False)
    resp = client.get("/model/info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["service_version"] == "1.1.0"
    assert body["name"] == "churn-classifier"
    assert body["alias"] == "champion"
    assert body["version"] == "test:fixture"


def test_metrics_endpoint_exposes_and_updates_prometheus_metrics(client, monkeypatch, trained_pipeline):
    from src.service import app as app_module

    before_ok = app_module.REQUESTS.labels("predict", "ok", "champion")._value.get()
    before_err = app_module.REQUESTS.labels("predict", "error", "champion")._value.get()

    assert client.post("/predict", json=VALID).status_code == 200
    after_ok = app_module.REQUESTS.labels("predict", "ok", "champion")._value.get()
    assert after_ok == before_ok + 1

    saved_model = app_module.holder.model
    try:
        app_module.holder.model = None
        assert client.post("/predict", json=VALID).status_code == 503
        after_err = app_module.REQUESTS.labels("predict", "error", "champion")._value.get()
        assert after_err == before_err + 1
    finally:
        app_module.holder.model = saved_model

    monkeypatch.setattr(
        app_module.holder, "load", lambda: setattr(app_module.holder, "model", trained_pipeline)
    )
    assert client.post("/reload").status_code == 200
    assert app_module.MODEL_LOADED._value.get() == 1.0

    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "text/plain" in resp.headers.get("content-type", "")
    text = resp.text
    assert "prediction_requests_total" in text
    assert "prediction_latency_seconds_bucket" in text
    assert "prediction_probability_bucket" in text
    assert "model_loaded" in text
    assert "canary_traffic_share" in text


def test_canary_routing_is_deterministic_and_splits_traffic(client, trained_pipeline):
    from src.service import app as app_module

    try:
        app_module.holder.canary_model = trained_pipeline
        app_module.holder.canary_version = "registry:churn-classifier@challenger"
        app_module.holder.canary_source = "registry"

        resp = client.post("/canary", json={"share": 0.25})
        assert resp.status_code == 200
        assert resp.json() == {
            "canary_share": 0.25,
            "canary_loaded": True,
            "canary_version": "registry:churn-classifier@challenger",
        }

        variants = []
        for idx in range(60):
            cid = f"cust-{idx:04d}"
            r1 = client.post("/predict", json=dict(VALID, customer_id=cid))
            r2 = client.post("/predict", json=dict(VALID, customer_id=cid))
            assert r1.status_code == 200
            assert r1.json()["model_variant"] == r2.json()["model_variant"]
            variants.append(r1.json()["model_variant"])

        assert "canary" in variants
        assert "champion" in variants

        metrics_text = client.get("/metrics").text
        assert 'variant="canary"' in metrics_text
        assert 'variant="champion"' in metrics_text
        assert "canary_traffic_share 0.25" in metrics_text
    finally:
        app_module.holder.canary_model = None
        app_module.holder.canary_version = "not-loaded"
        app_module.holder.canary_source = "none"
        client.post("/canary", json={"share": 0.0})
