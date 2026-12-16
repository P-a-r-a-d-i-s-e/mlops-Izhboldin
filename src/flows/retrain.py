from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import joblib
import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.exceptions import MissingContextError
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import TARGET, feature_columns, load_params, resolve
from src.data.prepare import clean
from src.evaluate import check_segment_gate, compute_segment_metrics
from src.train import build_pipeline


def _logger():
    try:
        return get_run_logger()
    except MissingContextError:
        return logging.getLogger(__name__)


@task(retries=2, retry_delay_seconds=30)
def collect_fresh_data(
    out: str = "data/raw/fresh.csv",
    drift: bool = True,
    n: int = 5000,
) -> str:
    """Сгенерировать или выгрузить свежий срез данных для проверки дрейфа."""
    cmd = [sys.executable, "-m", "src.data.generate", "--out", out, "--n", str(n)]
    if drift:
        cmd.append("--drift")
    subprocess.run(cmd, check=True, cwd=str(resolve(".")))
    return out


@task
def validate_fresh_data(
    current_csv: str,
    min_rows: int = 1000,
    max_missing_share: float = 0.05,
) -> dict[str, Any]:
    """Условие безопасности: не запускать переобучение на пустой или битой выгрузке."""
    path = resolve(current_csv) if not Path(current_csv).is_absolute() else Path(current_csv)
    if not path.exists():
        return {"ok": False, "n_rows": 0, "max_missing_share": 1.0, "reason": "файл не найден"}

    df = pd.read_csv(path)
    n_rows = int(len(df))
    missing_share = float(df.isna().mean().max()) if n_rows > 0 else 1.0
    if n_rows < min_rows:
        return {
            "ok": False,
            "n_rows": n_rows,
            "max_missing_share": round(missing_share, 6),
            "reason": f"слишком мало строк: {n_rows} < {min_rows}",
        }
    if missing_share > max_missing_share:
        return {
            "ok": False,
            "n_rows": n_rows,
            "max_missing_share": round(missing_share, 6),
            "reason": f"доля пропусков {missing_share:.3f} > {max_missing_share:.3f}",
        }
    return {
        "ok": True,
        "n_rows": n_rows,
        "max_missing_share": round(missing_share, 6),
        "reason": "ok",
    }


@task
def check_drift(current_csv: str) -> dict[str, Any]:
    """Запустить детектор дрейфа Evidently и прочитать JSON-сводку."""
    subprocess.run(
        [sys.executable, "-m", "src.monitoring.drift", "--current", current_csv],
        check=True,
        cwd=str(resolve(".")),
    )
    with open(resolve("reports/drift.json"), encoding="utf-8") as f:
        return json.load(f)


def current_production_metrics() -> dict[str, Any]:
    path = resolve("reports/production_metrics.json")
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    data = json.loads(text)
    return data.get("metrics", data) if isinstance(data, dict) else {}


@task
def retrain(current_csv: str = "data/raw/fresh.csv") -> dict[str, Any]:
    """Переобучить кандидата и честно сравнить со старой моделью на одном и том же тесте."""
    params = load_params()
    cols = feature_columns(params)
    threshold = float(params["evaluate"]["threshold"])
    min_roc_auc = float(params["evaluate"]["min_roc_auc"])
    seg_gate = float(params["evaluate"].get("min_roc_auc_segment", 0.70))
    min_seg_size = int(params["evaluate"].get("min_segment_size", 200))

    cur_path = resolve(current_csv) if not Path(current_csv).is_absolute() else Path(current_csv)
    fresh_df = clean(pd.read_csv(cur_path))
    fresh_train, fresh_test = train_test_split(
        fresh_df,
        test_size=0.25,
        random_state=int(params["seed"]),
        stratify=fresh_df[TARGET],
    )

    base_train_path = resolve(params["data"]["processed_dir"]) / "train.csv"
    if base_train_path.exists():
        base_train = pd.read_csv(base_train_path)
        train_df = pd.concat([base_train, fresh_train], ignore_index=True)
    else:
        train_df = fresh_train

    candidate_pipe = build_pipeline(params)
    candidate_pipe.fit(train_df[cols], train_df[TARGET])

    canary_path = resolve(params["service"].get("canary_path", "models/canary.joblib"))
    canary_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(candidate_pipe, canary_path)

    new_proba = candidate_pipe.predict_proba(fresh_test[cols])[:, 1]
    new_preds = (new_proba >= threshold).astype(int)
    y_test = fresh_test[TARGET]
    new_auc = float(roc_auc_score(y_test, new_proba))
    segments = compute_segment_metrics(fresh_test, new_proba, new_auc)
    failed_segments = check_segment_gate(segments, seg_gate, min_seg_size)
    gate_ok = (new_auc >= min_roc_auc) and not failed_segments

    prod_metrics = current_production_metrics()
    model_path = resolve(params["service"]["model_path"])
    if not prod_metrics or not model_path.exists():
        old_auc = 0.0
    else:
        old_pipe = joblib.load(model_path)
        old_proba = old_pipe.predict_proba(fresh_test[cols])[:, 1]
        old_auc = float(roc_auc_score(y_test, old_proba))

    return {
        "roc_auc": round(new_auc, 6),
        "old_roc_auc": round(old_auc, 6),
        "pr_auc": round(float(average_precision_score(y_test, new_proba)), 6),
        "f1": round(float(f1_score(y_test, new_preds)), 6),
        "gate_ok": bool(gate_ok),
        "failed_segments": [f"{s['split']}={s['segment']}" for s in failed_segments],
        "candidate_path": str(canary_path),
    }


def _parse_variant_metrics(metrics_text: str, variant: str) -> dict[str, float]:
    ok_val = 0.0
    err_val = 0.0
    for match in re.finditer(
        r"prediction_requests_total\{([^}]*)\}\s+([0-9.eE+-]+)",
        metrics_text,
    ):
        labels, val = match.group(1), float(match.group(2))
        if f'variant="{variant}"' not in labels:
            continue
        if 'status="ok"' in labels:
            ok_val += val
        elif 'status="error"' in labels:
            err_val += val
    total = ok_val + err_val
    return {"ok": ok_val, "error": err_val, "total": total}


@task
def run_canary_stage(
    service_url: str,
    canary_share: float = 0.05,
    wait_seconds: int = 5,
) -> dict[str, Any]:
    """Включить канарейку на малую долю трафика, проверить ошибки и при ухудшении откатить."""
    log = _logger()
    base = service_url.rstrip("/")
    try:
        before_text = httpx.get(f"{base}/metrics", timeout=5.0).text
        resp = httpx.post(f"{base}/canary", json={"share": canary_share}, timeout=10.0)
        resp.raise_for_status()
        canary_info = resp.json()
        if not canary_info.get("canary_loaded"):
            log.warning("канареечная модель не загружена сервисом — пропускаем канареечный этап")
            httpx.post(f"{base}/canary", json={"share": 0.0}, timeout=5.0)
            return {"checked": False, "passed": True, "reason": "canary_not_loaded"}

        if wait_seconds > 0:
            time.sleep(wait_seconds)

        after_text = httpx.get(f"{base}/metrics", timeout=5.0).text
        b = _parse_variant_metrics(before_text, "canary")
        a = _parse_variant_metrics(after_text, "canary")
        delta_total = max(0.0, a["total"] - b["total"])
        delta_err = max(0.0, a["error"] - b["error"])
        err_rate = (delta_err / delta_total) if delta_total > 0 else 0.0

        if delta_total > 0 and err_rate > 0.05:
            httpx.post(f"{base}/canary", json={"share": 0.0}, timeout=5.0)
            log.warning("канарейка ухудшила долю ошибок (%.2f%%) — откат CANARY_SHARE=0", err_rate * 100)
            return {"checked": True, "passed": False, "reason": f"canary_error_rate={err_rate:.3f}"}

        log.info("канарейка %.0f%% прошла без роста ошибок (запросов=%.0f)", canary_share * 100, delta_total)
        return {"checked": True, "passed": True, "reason": "ok", "canary_requests": int(delta_total)}
    except Exception as exc:
        log.warning(
            "сервис %s недоступен для канареечного этапа (%s) — продолжаем без онлайн-проверки", base, exc
        )
        return {"checked": False, "passed": True, "reason": f"service_unreachable: {exc}"}


def _try_promote_in_mlflow() -> None:
    params = load_params()
    cfg = params.get("mlflow", {})
    if not cfg.get("enabled"):
        return
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", cfg["tracking_uri"])
    from src.service.model_loader import _is_tracking_reachable

    if not _is_tracking_reachable(tracking_uri):
        return
    name = cfg["registered_model_name"]
    alias = params["service"].get("model_alias", "champion")
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=tracking_uri)
        versions = client.search_model_versions(f"name='{name}'")
        if not versions:
            return
        latest = max(versions, key=lambda v: int(v.version))
        client.set_registered_model_alias(name, alias, str(latest.version))
        client.transition_model_version_stage(
            name=name,
            version=str(latest.version),
            stage="Production",
            archive_existing_versions=True,
        )
    except Exception:
        pass


@task
def promote_and_reload(metrics: dict[str, Any], service_url: str) -> None:
    """Промоутнуть кандидата в прод, сбросить долю канарейки и перезагрузить сервис."""
    log = _logger()
    params = load_params()
    prod_model_path = resolve(params["service"]["model_path"])
    candidate_path = Path(metrics["candidate_path"])
    if candidate_path.exists():
        shutil.copy2(candidate_path, prod_model_path)

    payload = {
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
        "f1": metrics["f1"],
        "promoted_at": datetime.now(timezone.utc).isoformat(),
    }
    prod_metrics_path = resolve("reports/production_metrics.json")
    prod_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(prod_metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")

    _try_promote_in_mlflow()

    base = service_url.rstrip("/")
    try:
        httpx.post(f"{base}/canary", json={"share": 0.0}, timeout=10.0)
        httpx.post(f"{base}/reload", timeout=30.0).raise_for_status()
        log.info("сервис %s перезагрузил модель", base)
    except Exception as exc:
        log.warning("сервис не ответил на /reload: %s", exc)


@task
def write_retrain_log(record: dict[str, Any]) -> str:
    """Добавить строку с исходом прогона в reports/retrain_log.jsonl."""
    log_path = resolve("reports/retrain_log.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return str(log_path)


@flow(name="churn-retrain")
def retrain_flow(
    current_csv: str = "data/raw/fresh.csv",
    generate_fresh: bool = True,
    drift_data: bool = True,
    service_url: str = "http://localhost:8000",
    min_gain: float = 0.005,
    use_canary: bool = True,
    canary_share: float = 0.05,
    canary_wait_seconds: int = 5,
    min_rows: int = 1000,
    max_missing_share: float = 0.05,
) -> str:
    log = _logger()
    now = datetime.now(timezone.utc).isoformat()

    fresh = collect_fresh_data(out=current_csv, drift=drift_data) if generate_fresh else current_csv

    safety = validate_fresh_data(fresh, min_rows=min_rows, max_missing_share=max_missing_share)
    if not safety["ok"]:
        log.warning("переобучение отменено проверкой безопасности: %s", safety["reason"])
        write_retrain_log(
            {
                "timestamp": now,
                "outcome": "skipped",
                "reason": f"unsafe_data: {safety['reason']}",
                "n_rows": safety["n_rows"],
            }
        )
        return "skipped"

    drift = check_drift(fresh)
    if not drift.get("dataset_drift"):
        log.info("дрейфа нет — переобучение не требуется")
        write_retrain_log(
            {
                "timestamp": now,
                "outcome": "skipped",
                "reason": "no_drift",
                "share_of_drifted_columns": drift.get("share_of_drifted_columns", 0.0),
                "drifted_columns": drift.get("drifted_columns", []),
            }
        )
        return "skipped"

    log.info("дрейф в %s признаках: %s", drift.get("n_drifted_columns"), drift.get("drifted_columns"))
    new_metrics = retrain(fresh)
    gain = float(new_metrics["roc_auc"]) - float(new_metrics["old_roc_auc"])

    if not new_metrics["gate_ok"]:
        log.warning(
            "новая модель не прошла quality gate (сегменты: %s) — прод не трогаем",
            new_metrics["failed_segments"],
        )
        write_retrain_log(
            {
                "timestamp": now,
                "outcome": "rejected",
                "reason": "quality_gate_failed",
                "new_roc_auc": new_metrics["roc_auc"],
                "old_roc_auc": new_metrics["old_roc_auc"],
                "gain": round(gain, 6),
                "min_gain": min_gain,
                "drifted_columns": drift.get("drifted_columns", []),
            }
        )
        return "rejected"

    if gain < min_gain:
        log.warning("новая модель не лучше (прирост %.4f < %.4f) — прод не трогаем", gain, min_gain)
        write_retrain_log(
            {
                "timestamp": now,
                "outcome": "rejected",
                "reason": "insufficient_gain",
                "new_roc_auc": new_metrics["roc_auc"],
                "old_roc_auc": new_metrics["old_roc_auc"],
                "gain": round(gain, 6),
                "min_gain": min_gain,
                "drifted_columns": drift.get("drifted_columns", []),
            }
        )
        return "rejected"

    if use_canary:
        canary_res = run_canary_stage(
            service_url, canary_share=canary_share, wait_seconds=canary_wait_seconds
        )
        if not canary_res["passed"]:
            write_retrain_log(
                {
                    "timestamp": now,
                    "outcome": "rejected",
                    "reason": canary_res["reason"],
                    "new_roc_auc": new_metrics["roc_auc"],
                    "old_roc_auc": new_metrics["old_roc_auc"],
                    "gain": round(gain, 6),
                    "min_gain": min_gain,
                    "drifted_columns": drift.get("drifted_columns", []),
                }
            )
            return "rejected"

    promote_and_reload(new_metrics, service_url)
    log.info("модель промоутнута, прирост ROC-AUC %.4f", gain)
    write_retrain_log(
        {
            "timestamp": now,
            "outcome": "promoted",
            "reason": "ok",
            "new_roc_auc": new_metrics["roc_auc"],
            "old_roc_auc": new_metrics["old_roc_auc"],
            "gain": round(gain, 6),
            "min_gain": min_gain,
            "drifted_columns": drift.get("drifted_columns", []),
        }
    )
    return "promoted"


def main() -> None:
    parser = argparse.ArgumentParser(description="Prefect flow переобучения модели по дрейфу")
    parser.add_argument("--serve", action="store_true", help="запустить deployment по расписанию 03:00")
    parser.add_argument("--current", default="data/raw/fresh.csv", help="путь к свежему CSV")
    parser.add_argument("--no-generate", action="store_true", help="не генерировать fresh.csv заново")
    parser.add_argument("--no-drift-data", action="store_true", help="генерировать без --drift")
    parser.add_argument("--min-gain", type=float, default=0.005, help="минимальный прирост ROC-AUC")
    parser.add_argument("--no-canary", action="store_true", help="пропустить канареечный этап")
    parser.add_argument("--canary-wait", type=int, default=5, help="окно наблюдения канарейки, сек")
    parser.add_argument("--service-url", default="http://localhost:8000", help="URL FastAPI сервиса")
    args = parser.parse_args()

    if args.serve:
        retrain_flow.serve(name="nightly-retrain", cron="0 3 * * *")
        return

    outcome = retrain_flow(
        current_csv=args.current,
        generate_fresh=not args.no_generate,
        drift_data=not args.no_drift_data,
        service_url=args.service_url,
        min_gain=args.min_gain,
        use_canary=not args.no_canary,
        canary_wait_seconds=args.canary_wait,
    )
    print(f"OUTCOME={outcome}")


if __name__ == "__main__":
    main()
