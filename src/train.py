from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import PARAMS_PATH, TARGET, feature_columns, load_params, resolve
from src.features import build_preprocessor
from src.logging_setup import setup_logging

log = setup_logging()


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def data_md5(path: str = "data/raw/churn.csv") -> str:
    lock_path = resolve("dvc.lock")
    if not lock_path.exists():
        return "unknown"
    try:
        with open(lock_path, encoding="utf-8") as f:
            lock = yaml.safe_load(f) or {}
        for out in lock.get("stages", {}).get("generate", {}).get("outs", []):
            if out.get("path") == path:
                return str(out.get("md5", "unknown"))
    except Exception:
        return "unknown"
    return "unknown"


def build_model(params: dict[str, Any]) -> Any:
    train_cfg = params["train"]
    model_name = train_cfg["model"]
    model_params = dict(train_cfg.get(model_name, {}))
    seed = params["seed"]

    if model_name == "logreg":
        return LogisticRegression(random_state=seed, **model_params)
    if model_name == "random_forest":
        return RandomForestClassifier(random_state=seed, **model_params)
    if model_name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=seed, **model_params)
    raise ValueError(f"Unknown model: {model_name}")


def build_pipeline(params: dict[str, Any]) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor(params)),
            ("model", build_model(params)),
        ]
    )


def log_to_mlflow(
    params: dict[str, Any],
    pipe: Pipeline,
    metrics: dict[str, Any],
    input_example: pd.DataFrame,
    y_val: pd.Series,
    proba: np.ndarray,
    preds: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mlflow
    import mlflow.sklearn
    from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

    cfg = params["mlflow"]
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", cfg["tracking_uri"])
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg["experiment_name"])

    name = params["train"]["model"]
    model_cfg = params["train"].get(name, {})

    roc_path = resolve("reports/roc_curve.png")
    cm_path = resolve("reports/confusion_matrix.png")
    roc_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(y_val, proba, ax=ax)
    fig.savefig(roc_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(y_val, preds, ax=ax)
    fig.savefig(cm_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    with mlflow.start_run():
        mlflow.log_params({"model": name, "seed": params["seed"], "threshold": metrics["threshold"]})
        mlflow.log_params({f"{name}.{k}": v for k, v in model_cfg.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.set_tag("git_sha", git_sha())
        mlflow.set_tag("data_md5", data_md5())
        mlflow.log_artifact(str(PARAMS_PATH))
        mlflow.log_artifact(str(roc_path))
        mlflow.log_artifact(str(cm_path))
        mlflow.sklearn.log_model(
            pipe,
            artifact_path="model",
            input_example=input_example,
            registered_model_name=cfg["registered_model_name"],
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    params = load_params()
    seed = int(params["seed"])
    random.seed(seed)
    np.random.seed(seed)

    data_dir = resolve(params["data"]["processed_dir"])
    cols = feature_columns(params)
    model_name = params["train"]["model"]
    threshold = float(params["evaluate"]["threshold"])

    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")

    pipe = build_pipeline(params)
    pipe.fit(train_df[cols], train_df[TARGET])

    proba = pipe.predict_proba(val_df[cols])[:, 1]
    preds = (proba >= threshold).astype(int)
    y_val = val_df[TARGET]

    metrics = {
        "model": model_name,
        "threshold": threshold,
        "roc_auc": round(float(roc_auc_score(y_val, proba)), 6),
        "pr_auc": round(float(average_precision_score(y_val, proba)), 6),
        "f1": round(float(f1_score(y_val, preds)), 6),
    }

    model_path = resolve("models/model.joblib")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)

    meta = {
        "model": model_name,
        "model_params": params["train"].get(model_name, {}),
        "git_sha": git_sha(),
        "python_version": platform.python_version(),
        "features": cols,
        "seed": seed,
        "metrics": metrics,
    }
    meta_path = resolve("models/model_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")

    metrics_path = resolve("reports/train_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
        f.write("\n")

    log.info(
        "model=%s roc_auc=%.6f pr_auc=%.6f f1=%.6f",
        metrics["model"],
        metrics["roc_auc"],
        metrics["pr_auc"],
        metrics["f1"],
    )

    if params.get("mlflow", {}).get("enabled") and not args.no_mlflow:
        log_to_mlflow(params, pipe, metrics, train_df[cols].head(5), y_val, proba, preds)


if __name__ == "__main__":
    main()
