from __future__ import annotations

import json
import sys

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from src.config import TARGET, feature_columns, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


def main() -> None:
    params = load_params()
    data_dir = resolve(params["data"]["processed_dir"])
    cols = feature_columns(params)
    eval_cfg = params["evaluate"]
    threshold = float(eval_cfg["threshold"])
    gate = float(eval_cfg["min_roc_auc"])

    pipe = joblib.load(resolve("models/model.joblib"))
    test_df = pd.read_csv(data_dir / "test.csv")

    proba = pipe.predict_proba(test_df[cols])[:, 1]
    preds = (proba >= threshold).astype(int)
    y_test = test_df[TARGET]

    metrics = {
        "threshold": threshold,
        "min_roc_auc": gate,
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 6),
        "pr_auc": round(float(average_precision_score(y_test, proba)), 6),
        "f1": round(float(f1_score(y_test, preds)), 6),
    }

    metrics_path = resolve("reports/eval_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
        f.write("\n")

    fpr, tpr, _ = roc_curve(y_test, proba)
    step = max(1, len(fpr) // 200)
    points = [
        {"fpr": round(float(a), 6), "tpr": round(float(b), 6)}
        for a, b in zip(fpr[::step], tpr[::step], strict=True)
    ]
    roc_path = resolve("reports/roc.json")
    with open(roc_path, "w", encoding="utf-8") as f:
        json.dump(points, f, indent=2)
        f.write("\n")

    log.info(
        "test roc_auc=%.6f pr_auc=%.6f f1=%.6f gate=%.4f",
        metrics["roc_auc"],
        metrics["pr_auc"],
        metrics["f1"],
        gate,
    )

    if metrics["roc_auc"] < gate:
        log.error("ROC-AUC %.4f ниже порога %.4f", metrics["roc_auc"], gate)
        sys.exit(1)


if __name__ == "__main__":
    main()
