from __future__ import annotations

import hashlib
import json
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from src.config import feature_columns, load_params
from src.logging_setup import reset_request_id, set_request_id, setup_logging
from src.service.model_loader import holder
from src.service.schemas import (
    BatchPrediction,
    BatchRequest,
    CanaryConfigRequest,
    CanaryConfigResponse,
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

REQUESTS = Counter(
    "prediction_requests_total",
    "Число запросов предсказания",
    ["endpoint", "status", "variant"],
)
LATENCY = Histogram(
    "prediction_latency_seconds",
    "Время обработки запроса",
    ["endpoint", "variant"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
PROBA = Histogram(
    "prediction_probability",
    "Распределение предсказанных вероятностей",
    ["variant"],
    buckets=[i / 10 for i in range(11)],
)
MODEL_LOADED = Gauge("model_loaded", "1 — модель загружена, 0 — нет")
CANARY_SHARE_GAUGE = Gauge("canary_traffic_share", "Доля трафика, направляемая на канареечную модель")


def pick_model(customer_key: str) -> str:
    """Стабильная маршрутизация между champion и canary по MD5-хешу клиента."""
    if not holder.canary_loaded or holder.canary_share <= 0.0:
        return "champion"
    bucket = int(hashlib.md5(customer_key.encode("utf-8")).hexdigest(), 16) % 100
    return "canary" if bucket < holder.canary_share * 100 else "champion"


def _customer_routing_key(customer: Customer, header_id: str | None = None) -> str:
    if customer.customer_id:
        return customer.customer_id
    if header_id:
        return header_id
    return json.dumps(customer.model_dump(exclude={"customer_id"}), sort_keys=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        holder.load()
        MODEL_LOADED.set(1 if holder.loaded else 0)
        CANARY_SHARE_GAUGE.set(holder.canary_share)
        log.info(
            "модель загружена: version=%s source=%s canary=%s (share=%.2f)",
            holder.version,
            holder.source,
            holder.canary_version,
            holder.canary_share,
        )
    except Exception as exc:
        MODEL_LOADED.set(0)
        CANARY_SHARE_GAUGE.set(0.0)
        log.error("не удалось загрузить модель: %s", exc)
    yield
    MODEL_LOADED.set(0)


app = FastAPI(
    title="Churn Prediction Service",
    version="1.2.0",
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
        canary_loaded=holder.canary_loaded,
        canary_share=holder.canary_share,
        canary_version=holder.canary_version,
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


@app.get("/metrics", tags=["service"])
def metrics() -> Response:
    """Метрики сервиса в формате Prometheus."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/reload", response_model=ReloadResponse, tags=["service"])
def reload_model() -> ReloadResponse:
    """Перезагрузить модель без рестарта процесса."""
    try:
        holder.load()
        MODEL_LOADED.set(1 if holder.loaded else 0)
        CANARY_SHARE_GAUGE.set(holder.canary_share)
    except Exception as exc:
        MODEL_LOADED.set(1 if holder.loaded else 0)
        log.error("ошибка перезагрузки модели: %s", exc)
        raise HTTPException(status_code=503, detail=f"Не удалось перезагрузить модель: {exc}") from exc
    log.info(
        "модель перезагружена: version=%s source=%s canary=%s",
        holder.version,
        holder.source,
        holder.canary_version,
    )
    return ReloadResponse(status="reloaded", source=holder.source, model_version=holder.version)


@app.post("/canary", response_model=CanaryConfigResponse, tags=["service"])
def configure_canary(cfg: CanaryConfigRequest) -> CanaryConfigResponse:
    """Настроить долю трафика на канареечную модель @challenger."""
    holder.set_canary_share(cfg.share)
    if cfg.share > 0.0 and not holder.canary_loaded:
        holder.load_canary()
    CANARY_SHARE_GAUGE.set(holder.canary_share)
    log.info(
        "канарейка обновлена: share=%.2f loaded=%s version=%s",
        holder.canary_share,
        holder.canary_loaded,
        holder.canary_version,
    )
    return CanaryConfigResponse(
        canary_share=holder.canary_share,
        canary_loaded=holder.canary_loaded,
        canary_version=holder.canary_version,
    )


@app.post("/predict", response_model=Prediction, tags=["inference"])
def predict(customer: Customer, request: Request) -> Prediction:
    start = time.perf_counter()
    variant = pick_model(_customer_routing_key(customer, request.headers.get("X-Customer-ID")))
    try:
        if not holder.loaded:
            raise HTTPException(status_code=503, detail="Модель не загружена")
        params = load_params()
        threshold = float(params["evaluate"]["threshold"])
        df = _to_dataframe([customer], feature_columns(params))
        active_model = holder.canary_model if variant == "canary" else holder.model
        active_version = holder.canary_version if variant == "canary" else holder.version
        proba = float(active_model.predict_proba(df)[0, 1])
        result = Prediction(
            churn_probability=round(proba, 6),
            churn=int(proba >= threshold),
            threshold=threshold,
            model_version=active_version,
            model_variant=variant,
        )
        PROBA.labels(variant=variant).observe(proba)
        REQUESTS.labels("predict", "ok", variant).inc()
        return result
    except Exception:
        REQUESTS.labels("predict", "error", variant).inc()
        raise
    finally:
        LATENCY.labels("predict", variant).observe(time.perf_counter() - start)


@app.post("/predict/batch", response_model=BatchPrediction, tags=["inference"])
def predict_batch(batch: BatchRequest, request: Request) -> BatchPrediction:
    start = time.perf_counter()
    header_id = request.headers.get("X-Customer-ID")
    overall_variant = "champion"
    try:
        if not holder.loaded:
            raise HTTPException(status_code=503, detail="Модель не загружена")
        params = load_params()
        threshold = float(params["evaluate"]["threshold"])
        cols = feature_columns(params)

        if not holder.canary_loaded or holder.canary_share <= 0.0:
            df = _to_dataframe(batch.items, cols)
            probas = holder.model.predict_proba(df)[:, 1]
            predictions = [
                Prediction(
                    churn_probability=round(float(p), 6),
                    churn=int(p >= threshold),
                    threshold=threshold,
                    model_version=holder.version,
                    model_variant="champion",
                )
                for p in probas
            ]
            for p in probas:
                PROBA.labels(variant="champion").observe(float(p))
            REQUESTS.labels("predict_batch", "ok", "champion").inc()
            return BatchPrediction(predictions=predictions, count=len(predictions))

        variants = [pick_model(_customer_routing_key(item, header_id)) for item in batch.items]
        predictions_opt: list[Prediction | None] = [None] * len(batch.items)
        for v in ("champion", "canary"):
            idxs = [i for i, var in enumerate(variants) if var == v]
            if not idxs:
                continue
            sub_df = _to_dataframe([batch.items[i] for i in idxs], cols)
            active_model = holder.canary_model if v == "canary" else holder.model
            active_version = holder.canary_version if v == "canary" else holder.version
            probas = active_model.predict_proba(sub_df)[:, 1]
            for pos, p in zip(idxs, probas, strict=True):
                prob_val = float(p)
                PROBA.labels(variant=v).observe(prob_val)
                predictions_opt[pos] = Prediction(
                    churn_probability=round(prob_val, 6),
                    churn=int(prob_val >= threshold),
                    threshold=threshold,
                    model_version=active_version,
                    model_variant=v,
                )
        if any(v == "canary" for v in variants) and not any(v == "champion" for v in variants):
            overall_variant = "canary"
        REQUESTS.labels("predict_batch", "ok", overall_variant).inc()
        return BatchPrediction(
            predictions=[p for p in predictions_opt if p is not None],
            count=len(batch.items),
        )
    except Exception:
        REQUESTS.labels("predict_batch", "error", overall_variant).inc()
        raise
    finally:
        LATENCY.labels("predict_batch", overall_variant).observe(time.perf_counter() - start)


@app.post("/explain", response_model=Explanation, tags=["inference"])
def explain(customer: Customer, request: Request) -> Explanation:
    """Вклад каждого признака в предсказание."""
    start = time.perf_counter()
    variant = pick_model(_customer_routing_key(customer, request.headers.get("X-Customer-ID")))
    try:
        if not holder.loaded:
            raise HTTPException(status_code=503, detail="Модель не загружена")
        params = load_params()
        threshold = float(params["evaluate"]["threshold"])
        df = _to_dataframe([customer], feature_columns(params))
        active_model = holder.canary_model if variant == "canary" else holder.model
        active_version = holder.canary_version if variant == "canary" else holder.version
        proba = float(active_model.predict_proba(df)[0, 1])

        pre = active_model.named_steps["preprocess"]
        est = active_model.named_steps["model"]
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
        PROBA.labels(variant=variant).observe(proba)
        REQUESTS.labels("explain", "ok", variant).inc()
        return Explanation(
            churn_probability=round(proba, 6),
            churn=int(proba >= threshold),
            method=method,
            top_features=top_features,
            model_version=active_version,
            model_variant=variant,
        )
    except Exception:
        REQUESTS.labels("explain", "error", variant).inc()
        raise
    finally:
        LATENCY.labels("explain", variant).observe(time.perf_counter() - start)
