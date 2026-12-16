from __future__ import annotations

import json
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from src.config import TARGET, feature_columns, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


def compute_segment_metrics(df: pd.DataFrame, proba: np.ndarray, overall_auc: float) -> list[dict[str, Any]]:
    work = df.copy()
    work["_proba"] = proba
    work["tenure_bucket"] = pd.cut(
        work["tenure_months"],
        bins=[-1, 12, 36, 10000],
        labels=["0-12m", "13-36m", "37m+"],
    )

    rows: list[dict[str, Any]] = []
    for by in ("contract_type", "internet_service", "tenure_bucket"):
        for segment, group in work.groupby(by, observed=False):
            if group[TARGET].nunique() < 2:
                continue
            auc = float(roc_auc_score(group[TARGET], group["_proba"]))
            rows.append(
                {
                    "split": by,
                    "segment": str(segment),
                    "size": int(len(group)),
                    "roc_auc": round(auc, 6),
                    "diff_vs_overall": round(auc - overall_auc, 6),
                }
            )
    return rows


def check_segment_gate(
    segments: list[dict[str, Any]],
    min_roc_auc_segment: float,
    min_segment_size: int = 200,
) -> list[dict[str, Any]]:
    return [
        seg for seg in segments if seg["size"] > min_segment_size and seg["roc_auc"] < min_roc_auc_segment
    ]


def main() -> None:
    params = load_params()
    data_dir = resolve(params["data"]["processed_dir"])
    cols = feature_columns(params)
    eval_cfg = params["evaluate"]
    threshold = float(eval_cfg["threshold"])
    gate = float(eval_cfg["min_roc_auc"])
    seg_gate = float(eval_cfg.get("min_roc_auc_segment", 0.70))
    min_seg_size = int(eval_cfg.get("min_segment_size", 200))

    pipe = joblib.load(resolve("models/model.joblib"))
    test_df = pd.read_csv(data_dir / "test.csv")

    proba = pipe.predict_proba(test_df[cols])[:, 1]
    preds = (proba >= threshold).astype(int)
    y_test = test_df[TARGET]
    overall_auc = float(roc_auc_score(y_test, proba))
    segments = compute_segment_metrics(test_df, proba, overall_auc)
    failed_segments = check_segment_gate(segments, seg_gate, min_seg_size)

    metrics = {
        "threshold": threshold,
        "min_roc_auc": gate,
        "min_roc_auc_segment": seg_gate,
        "min_segment_size": min_seg_size,
        "roc_auc": round(overall_auc, 6),
        "pr_auc": round(float(average_precision_score(y_test, proba)), 6),
        "f1": round(float(f1_score(y_test, preds)), 6),
        "segments": segments,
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
        "test roc_auc=%.6f pr_auc=%.6f f1=%.6f gate=%.4f seg_gate=%.4f",
        metrics["roc_auc"],
        metrics["pr_auc"],
        metrics["f1"],
        gate,
        seg_gate,
    )

    if metrics["roc_auc"] < gate:
        log.error("ROC-AUC %.4f ниже порога %.4f", metrics["roc_auc"], gate)
        sys.exit(1)

    if failed_segments:
        for seg in failed_segments:
            log.error(
                "сегмент %s=%s (n=%d) провалил порог %.4f: roc_auc=%.4f",
                seg["split"],
                seg["segment"],
                seg["size"],
                seg_gate,
                seg["roc_auc"],
            )
        sys.exit(1)


if __name__ == "__main__":
    main()
