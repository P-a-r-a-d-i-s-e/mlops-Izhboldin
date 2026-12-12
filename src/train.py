from __future__ import annotations

import json
import platform
import random
import subprocess
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import TARGET, feature_columns, load_params, resolve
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


def main() -> None:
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

    pipe = Pipeline(
        [
            ("preprocess", build_preprocessor(params)),
            ("model", build_model(params)),
        ]
    )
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


if __name__ == "__main__":
    main()
