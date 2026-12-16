from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from src.config import feature_columns, load_params
from src.logging_setup import reset_request_id, set_request_id, setup_logging
from src.service.model_loader import holder
from src.service.schemas import (
    BatchPrediction,
    BatchRequest,
    Customer,
    Explanation,
    FeatureContribution,
    HealthResponse,
    ModelInfoResponse,
    Prediction,
    ReadyResponse,
    ReloadResponse,
)

log = setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        holder.load()
        log.info("модель загружена: version=%s source=%s", holder.version, holder.source)
    except Exception as exc:
        log.error("не удалось загрузить модель: %s", exc)
    yield


app = FastAPI(
    title="Churn Prediction Service",
    version="1.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    token = set_request_id(request_id)
    start = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        reset_request_id(token)
    token = set_request_id(request_id)
    try:
        log.info(
            "%s %s status=%d duration_ms=%.2f",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
    finally:
        reset_request_id(token)
    response.headers["X-Request-ID"] = request_id
    return response


def _to_dataframe(items: list[Customer], cols: list[str]) -> pd.DataFrame:
    df = pd.DataFrame([item.model_dump() for item in items])[cols]
    if "total_charges" in df.columns:
        df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    return df


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    """Жив ли процесс и загружена ли модель."""
    return HealthResponse(
        status="ok" if holder.loaded else "degraded",
        model_loaded=holder.loaded,
        model_version=holder.version,
    )


@app.get("/ready", response_model=ReadyResponse, tags=["service"])
def ready() -> ReadyResponse:
    """Готов ли сервис принимать трафик."""
    if not holder.loaded:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return ReadyResponse(status="ready", model_version=holder.version)


@app.get("/model/info", response_model=ModelInfoResponse, tags=["service"])
def model_info() -> ModelInfoResponse:
    """Версия сервиса и метаданные загруженной модели."""
    if not holder.loaded:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    details = holder.version_details()
    return ModelInfoResponse(service_version=app.version, **details)


@app.post("/reload", response_model=ReloadResponse, tags=["service"])
def reload_model() -> ReloadResponse:
    """Перезагрузить модель без рестарта процесса."""
    try:
        holder.load()
    except Exception as exc:
        log.error("ошибка перезагрузки модели: %s", exc)
        raise HTTPException(status_code=503, detail=f"Не удалось перезагрузить модель: {exc}") from exc
    log.info("модель перезагружена: version=%s source=%s", holder.version, holder.source)
    return ReloadResponse(status="reloaded", source=holder.source, model_version=holder.version)


@app.post("/predict", response_model=Prediction, tags=["inference"])
def predict(customer: Customer) -> Prediction:
    if not holder.loaded:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    params = load_params()
    threshold = float(params["evaluate"]["threshold"])
    df = _to_dataframe([customer], feature_columns(params))
    proba = float(holder.model.predict_proba(df)[0, 1])
    return Prediction(
        churn_probability=round(proba, 6),
        churn=int(proba >= threshold),
        threshold=threshold,
        model_version=holder.version,
    )


@app.post("/predict/batch", response_model=BatchPrediction, tags=["inference"])
def predict_batch(batch: BatchRequest) -> BatchPrediction:
    if not holder.loaded:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    params = load_params()
    threshold = float(params["evaluate"]["threshold"])
    df = _to_dataframe(batch.items, feature_columns(params))
    probas = holder.model.predict_proba(df)[:, 1]
    predictions = [
        Prediction(
            churn_probability=round(float(p), 6),
            churn=int(p >= threshold),
            threshold=threshold,
            model_version=holder.version,
        )
        for p in probas
    ]
    return BatchPrediction(predictions=predictions, count=len(predictions))


@app.post("/explain", response_model=Explanation, tags=["inference"])
def explain(customer: Customer) -> Explanation:
    """Вклад каждого признака в предсказание."""
    if not holder.loaded:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    params = load_params()
    threshold = float(params["evaluate"]["threshold"])
    df = _to_dataframe([customer], feature_columns(params))
    proba = float(holder.model.predict_proba(df)[0, 1])

    pre = holder.model.named_steps["preprocess"]
    est = holder.model.named_steps["model"]
    transformed = pre.transform(df)
    feature_names = [name.split("__", 1)[-1] for name in pre.get_feature_names_out()]

    if hasattr(est, "coef_"):
        raw_values = np.asarray(est.coef_[0], dtype=float) * np.asarray(transformed[0], dtype=float)
        method = "linear_contribution"
    elif hasattr(est, "feature_importances_"):
        raw_values = np.asarray(est.feature_importances_, dtype=float)
        method = "global_importance"
    else:
        raise HTTPException(status_code=500, detail="Модель не поддерживает объяснение признаков")

    top_idx = np.argsort(np.abs(raw_values))[::-1][:5]
    top_features = [
        FeatureContribution(feature=feature_names[i], contribution=round(float(raw_values[i]), 6))
        for i in top_idx
    ]
    return Explanation(
        churn_probability=round(proba, 6),
        churn=int(proba >= threshold),
        method=method,
        top_features=top_features,
        model_version=holder.version,
    )
