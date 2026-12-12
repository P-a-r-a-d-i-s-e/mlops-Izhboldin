from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import roc_auc_score


def evaluate_version(model_uri: str, test_df: pd.DataFrame, cols: list[str], target: str) -> float:
    model = mlflow.sklearn.load_model(model_uri)
    proba = model.predict_proba(test_df[cols])[:, 1]
    return float(roc_auc_score(test_df[target], proba))


def promote_version(client: MlflowClient, name: str, version: str, alias: str) -> None:
    client.set_registered_model_alias(name, alias, version)
    client.transition_model_version_stage(
        name=name,
        version=version,
        stage="Production",
        archive_existing_versions=True,
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from src.config import TARGET, feature_columns, load_params, resolve
    from src.logging_setup import setup_logging

    log = setup_logging()

    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default=None)
    args = parser.parse_args()

    params = load_params()
    cfg = params["mlflow"]
    svc = params["service"]
    min_delta = float(params["promote"]["min_delta"])
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", cfg["tracking_uri"])
    name = cfg["registered_model_name"]
    alias = svc.get("model_alias", "champion")

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    versions = client.search_model_versions(f"name='{name}'")
    if not versions:
        raise RuntimeError(f"Нет зарегистрированных версий модели {name}")

    candidate = (
        next((v for v in versions if str(v.version) == str(args.version)), None)
        if args.version
        else max(versions, key=lambda v: int(v.version))
    )
    if candidate is None:
        raise ValueError(f"Версия {args.version} не найдена для {name}")

    test_df = pd.read_csv(resolve(params["data"]["processed_dir"]) / "test.csv")
    cols = feature_columns(params)
    candidate_auc = evaluate_version(f"models:/{name}/{candidate.version}", test_df, cols, TARGET)

    try:
        current = client.get_model_version_by_alias(name, alias)
    except Exception:
        current = None

    if current is None:
        promote_version(client, name, str(candidate.version), alias)
        log.info("Промоут v%s (первый @%s), test roc_auc=%.6f", candidate.version, alias, candidate_auc)
        return

    if str(current.version) == str(candidate.version):
        log.info("Версия v%s уже является @%s (roc_auc=%.6f)", candidate.version, alias, candidate_auc)
        return

    current_auc = evaluate_version(f"models:/{name}@{alias}", test_df, cols, TARGET)
    delta = candidate_auc - current_auc
    log.info(
        "Сравнение на test: candidate v%s=%.6f vs @%s v%s=%.6f (delta=%+.6f, min_delta=%.4f)",
        candidate.version,
        candidate_auc,
        alias,
        current.version,
        current_auc,
        delta,
        min_delta,
    )

    if delta >= min_delta:
        promote_version(client, name, str(candidate.version), alias)
        log.info("Промоут выполнен: v%s -> @%s / Production", candidate.version, alias)
    else:
        log.info("Промоут отклонён: прирост %.6f меньше порога %.4f", delta, min_delta)


if __name__ == "__main__":
    main()
