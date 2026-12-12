from __future__ import annotations

import json
import os
import socket
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import joblib

from src.config import feature_columns, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


def _is_tracking_reachable(tracking_uri: str, timeout: float = 1.5) -> bool:
    if not tracking_uri.startswith(("http://", "https://")):
        return True
    parsed = urlparse(tracking_uri)
    host = parsed.hostname
    if not host:
        return False
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class ModelHolder:
    def __init__(self) -> None:
        self.model: Any = None
        self.version: str = "not-loaded"
        self.source: str = "none"

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        params = load_params()
        if params.get("mlflow", {}).get("enabled"):
            uri = self._try_registry(params)
            if uri is not None:
                self.check_signature(uri)
                return
        self._load_local(params)

    def _try_registry(self, params: dict[str, Any]) -> str | None:
        cfg = params["mlflow"]
        svc = params["service"]
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", cfg["tracking_uri"])
        if not _is_tracking_reachable(tracking_uri):
            log.warning("MLflow Registry недоступен (%s), берём локальный файл", tracking_uri)
            return None

        name = cfg["registered_model_name"]
        alias = svc.get("model_alias")
        stage = svc.get("model_stage", "Production")

        candidates = []
        if alias:
            candidates.append((f"models:/{name}@{alias}", f"registry:{name}@{alias}"))
        if stage:
            candidates.append((f"models:/{name}/{stage}", f"registry:{name}/{stage}"))

        try:
            import mlflow
            import mlflow.sklearn

            mlflow.set_tracking_uri(tracking_uri)
            for uri, label in candidates:
                try:
                    self.model = mlflow.sklearn.load_model(uri)
                    self.version = label
                    self.source = "registry"
                    return uri
                except Exception:
                    continue
        except Exception as exc:
            log.warning("MLflow Registry недоступен (%s), берём локальный файл", exc)
            return None

        log.warning("Модель %s не найдена в MLflow Registry, берём локальный файл", name)
        return None

    def check_signature(self, model_uri: str) -> None:
        import mlflow

        signature = mlflow.models.get_model_info(model_uri).signature
        if signature is None:
            log.warning("У модели нет сигнатуры — обучите с input_example")
            return
        expected = set(feature_columns(load_params()))
        actual = {col.name for col in signature.inputs.inputs}
        if actual != expected:
            raise RuntimeError(
                f"Сигнатура разошлась с конфигом: лишние {sorted(actual - expected)}, "
                f"недостающие {sorted(expected - actual)}"
            )

    def _load_local(self, params: dict[str, Any]) -> None:
        model_path = resolve(params["service"]["model_path"])
        self.model = joblib.load(model_path)
        self.source = "local"
        meta_path = resolve("models/model_meta.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.version = f"local:{meta.get('model', 'unknown')}:{meta.get('git_sha', 'unknown')}"
        else:
            self.version = "local:unknown"

    def version_details(self) -> dict[str, Any]:
        params = load_params()
        cfg = params["mlflow"]
        svc = params["service"]
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", cfg["tracking_uri"])
        name = cfg["registered_model_name"]
        alias = svc.get("model_alias", "champion")

        if cfg.get("enabled") and _is_tracking_reachable(tracking_uri):
            try:
                from mlflow.tracking import MlflowClient

                client = MlflowClient(tracking_uri=tracking_uri)
                mv = client.get_model_version_by_alias(name, alias)
                run = client.get_run(mv.run_id)
                created_at = datetime.fromtimestamp(mv.creation_timestamp / 1000, tz=timezone.utc).isoformat()
                return {
                    "source": "registry",
                    "name": name,
                    "alias": alias,
                    "version": str(mv.version),
                    "created_at": created_at,
                    "run_id": mv.run_id,
                    "git_sha": run.data.tags.get("git_sha", "unknown"),
                }
            except Exception as exc:
                log.warning("Не удалось получить метаданные из Registry (%s)", exc)

        meta_path = resolve("models/model_meta.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return {
                "source": "local",
                "name": name,
                "alias": alias,
                "version": self.version,
                "created_at": "unknown",
                "run_id": "unknown",
                "git_sha": meta.get("git_sha", "unknown"),
            }
        return {"source": self.source, "name": name, "alias": alias, "version": self.version}


holder = ModelHolder()
