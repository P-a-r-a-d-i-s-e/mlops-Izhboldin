from __future__ import annotations

import json
import os
import pickle
import socket
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import httpx
import joblib
import yaml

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


def _validate_signature_columns(actual: set[str] | None, params: dict[str, Any]) -> None:
    if actual is None:
        log.warning("У модели нет сигнатуры — обучите с input_example")
        return
    expected = set(feature_columns(params))
    if actual != expected:
        raise RuntimeError(
            f"Сигнатура разошлась с конфигом: лишние {sorted(actual - expected)}, "
            f"недостающие {sorted(expected - actual)}"
        )


def _extract_signature_from_mlmodel(mlmodel_text: str) -> set[str] | None:
    meta = yaml.safe_load(mlmodel_text) or {}
    inputs_raw = (meta.get("signature") or {}).get("inputs")
    if not inputs_raw:
        return None
    inputs_list = json.loads(inputs_raw) if isinstance(inputs_raw, str) else inputs_raw
    return {str(col["name"]) for col in inputs_list if "name" in col}


class ModelHolder:
    def __init__(self) -> None:
        self.model: Any = None
        self.version: str = "not-loaded"
        self.source: str = "none"
        self._http_signature_cols: set[str] | None = None

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        params = load_params()
        if params.get("mlflow", {}).get("enabled"):
            uri = self._try_registry(params)
            if uri is not None:
                if uri == "http":
                    _validate_signature_columns(self._http_signature_cols, params)
                else:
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
        except ImportError:
            return self._try_registry_http(tracking_uri, name, alias, stage)

        try:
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

    def _try_registry_http(
        self,
        tracking_uri: str,
        name: str,
        alias: str | None,
        stage: str | None,
    ) -> str | None:
        base = tracking_uri.rstrip("/")
        candidates: list[tuple[dict[str, Any], str]] = []
        try:
            with httpx.Client(timeout=5.0) as client:
                if alias:
                    resp = client.get(
                        f"{base}/api/2.0/mlflow/registered-models/alias",
                        params={"name": name, "alias": alias},
                    )
                    if resp.status_code == 200:
                        mv = resp.json().get("model_version")
                        if mv:
                            candidates.append((mv, f"registry:{name}@{alias}"))
                if stage:
                    resp = client.get(
                        f"{base}/api/2.0/mlflow/registered-models/get-latest-versions",
                        params=[("name", name), ("stages", stage)],
                    )
                    if resp.status_code == 200:
                        versions = resp.json().get("model_versions") or []
                        if versions:
                            candidates.append((versions[0], f"registry:{name}/{stage}"))

                for mv, label in candidates:
                    run_id = mv.get("run_id")
                    if not run_id:
                        continue
                    source = str(mv.get("source") or "")
                    subpath = source.split("/artifacts/", 1)[1] if "/artifacts/" in source else "model"
                    subpath = subpath.strip("/") or "model"

                    pkl_resp = client.get(
                        f"{base}/get-artifact",
                        params={"path": f"{subpath}/model.pkl", "run_uuid": run_id},
                    )
                    if pkl_resp.status_code != 200:
                        continue

                    mlmodel_resp = client.get(
                        f"{base}/get-artifact",
                        params={"path": f"{subpath}/MLmodel", "run_uuid": run_id},
                    )
                    sig_cols = (
                        _extract_signature_from_mlmodel(mlmodel_resp.text)
                        if mlmodel_resp.status_code == 200
                        else None
                    )
                    self.model = pickle.loads(pkl_resp.content)
                    self.version = label
                    self.source = "registry"
                    self._http_signature_cols = sig_cols
                    return "http"
        except Exception as exc:
            log.warning("MLflow Registry недоступен (%s), берём локальный файл", exc)
            return None

        log.warning("Модель %s не найдена в MLflow Registry, берём локальный файл", name)
        return None

    def check_signature(self, model_uri: str) -> None:
        import mlflow

        signature = mlflow.models.get_model_info(model_uri).signature
        actual = {col.name for col in signature.inputs.inputs} if signature is not None else None
        _validate_signature_columns(actual, load_params())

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
            except ImportError:
                details = self._version_details_http(tracking_uri, name, alias)
                if details is not None:
                    return details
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

    def _version_details_http(
        self,
        tracking_uri: str,
        name: str,
        alias: str,
    ) -> dict[str, Any] | None:
        base = tracking_uri.rstrip("/")
        try:
            with httpx.Client(timeout=3.0) as client:
                mv_resp = client.get(
                    f"{base}/api/2.0/mlflow/registered-models/alias",
                    params={"name": name, "alias": alias},
                )
                if mv_resp.status_code != 200:
                    return None
                mv = mv_resp.json()["model_version"]
                run_id = mv["run_id"]
                git_sha = "unknown"
                run_resp = client.get(f"{base}/api/2.0/mlflow/runs/get", params={"run_id": run_id})
                if run_resp.status_code == 200:
                    tags = run_resp.json().get("run", {}).get("data", {}).get("tags", [])
                    for t in tags:
                        if t.get("key") == "git_sha":
                            git_sha = str(t.get("value", "unknown"))
                            break
                ts_ms = int(mv.get("creation_timestamp", 0))
                created_at = (
                    datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).isoformat() if ts_ms else "unknown"
                )
                return {
                    "source": "registry",
                    "name": name,
                    "alias": alias,
                    "version": str(mv["version"]),
                    "created_at": created_at,
                    "run_id": run_id,
                    "git_sha": git_sha,
                }
        except Exception as exc:
            log.warning("Не удалось получить метаданные из Registry (%s)", exc)
            return None


holder = ModelHolder()
