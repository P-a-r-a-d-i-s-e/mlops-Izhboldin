from __future__ import annotations

import json
import pickle

import httpx
import pytest
import yaml

from src.config import feature_columns
from src.service.model_loader import ModelHolder, _is_tracking_reachable


def test_unreachable_tracking_fails_fast():
    assert _is_tracking_reachable("http://127.0.0.1:59999", timeout=0.2) is False


def test_http_registry_loads_champion_and_checks_signature(trained_pipeline, params, monkeypatch):
    cols = feature_columns(params)
    mlmodel_text = yaml.safe_dump({"signature": {"inputs": json.dumps([{"name": c} for c in cols])}})
    pkl_bytes = pickle.dumps(trained_pipeline)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/2.0/mlflow/registered-models/alias":
            return httpx.Response(
                200,
                json={
                    "model_version": {
                        "version": "3",
                        "run_id": "run123",
                        "source": "mlflow-artifacts:/1/run123/artifacts/model",
                    }
                },
            )
        if request.url.path == "/get-artifact" and request.url.params["path"] == "model/model.pkl":
            return httpx.Response(200, content=pkl_bytes)
        if request.url.path == "/get-artifact" and request.url.params["path"] == "model/MLmodel":
            return httpx.Response(200, text=mlmodel_text)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client

    def mock_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", mock_client)
    mh = ModelHolder()
    res = mh._try_registry_http("http://mlflow:5000", "churn-classifier", "champion", "Production")
    assert res == "http"
    assert mh.source == "registry"
    assert mh.version == "registry:churn-classifier@champion"
    assert mh._http_signature_cols == set(cols)


def test_http_registry_signature_mismatch_raises(trained_pipeline, params, monkeypatch):
    mlmodel_text = yaml.safe_dump({"signature": {"inputs": json.dumps([{"name": "wrong_col"}])}})
    pkl_bytes = pickle.dumps(trained_pipeline)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/2.0/mlflow/registered-models/alias":
            return httpx.Response(
                200,
                json={"model_version": {"version": "3", "run_id": "run123", "source": "artifacts/model"}},
            )
        if request.url.path == "/get-artifact" and request.url.params["path"] == "model/model.pkl":
            return httpx.Response(200, content=pkl_bytes)
        if request.url.path == "/get-artifact" and request.url.params["path"] == "model/MLmodel":
            return httpx.Response(200, text=mlmodel_text)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client

    def mock_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", mock_client)
    monkeypatch.setattr("src.service.model_loader._is_tracking_reachable", lambda *_: True)

    mh = ModelHolder()
    monkeypatch.setattr(
        mh,
        "_try_registry",
        lambda p: mh._try_registry_http("http://mlflow:5000", "churn-classifier", "champion", "Production"),
    )
    with pytest.raises(RuntimeError, match="Сигнатура разошлась"):
        mh.load()
