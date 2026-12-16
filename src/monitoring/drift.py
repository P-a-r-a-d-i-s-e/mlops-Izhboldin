from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import TARGET, feature_columns, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


def build_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str],
    drift_share: float = 0.3,
):
    from evidently import ColumnMapping
    from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
    from evidently.report import Report

    params = load_params()
    feat_cfg = params.get("features", {})
    num_cols = [c for c in feat_cfg.get("numeric", []) if c in columns]
    cat_cols = [c for c in feat_cfg.get("categorical", []) + feat_cfg.get("binary", []) if c in columns]

    has_target = TARGET in reference.columns and TARGET in current.columns
    keep = [c for c in columns if c in reference.columns and c in current.columns]
    presets: list[Any] = [DataDriftPreset(drift_share=drift_share)]
    if has_target:
        keep.append(TARGET)
        presets.append(TargetDriftPreset())

    mapping = ColumnMapping(
        target=TARGET if has_target else None,
        numerical_features=num_cols or None,
        categorical_features=cat_cols or None,
    )
    report = Report(metrics=presets)
    report.run(reference_data=reference[keep], current_data=current[keep], column_mapping=mapping)
    return report


def summarize(report: Any) -> dict[str, Any]:
    """Достаём из отчёта Evidently ключевую сводку для автоматики."""
    payload = report.as_dict()
    metrics = payload.get("metrics", [])

    dataset_res: dict[str, Any] = {}
    table_res: dict[str, Any] = {}
    target_res: dict[str, Any] | None = None

    for item in metrics:
        metric_name = item.get("metric", "")
        res = item.get("result", {})
        if metric_name == "DatasetDriftMetric" and not dataset_res:
            dataset_res = res
        elif "drift_by_columns" in res and not table_res:
            table_res = res
        elif metric_name == "ColumnDriftMetric" and res.get("column_name") == TARGET:
            target_res = {
                "column": TARGET,
                "drift_detected": bool(res.get("drift_detected", False)),
                "stattest_name": res.get("stattest_name"),
                "drift_score": round(float(res["drift_score"]), 6)
                if res.get("drift_score") is not None
                else None,
            }

    base = dataset_res or table_res
    by_column = table_res.get("drift_by_columns", {})
    summary: dict[str, Any] = {
        "dataset_drift": bool(base.get("dataset_drift", False)),
        "share_of_drifted_columns": round(float(base.get("share_of_drifted_columns", 0.0)), 6),
        "n_drifted_columns": int(base.get("number_of_drifted_columns", 0)),
        "drifted_columns": sorted(n for n, info in by_column.items() if info.get("drift_detected")),
        "columns": {
            name: {
                "drift_detected": bool(info.get("drift_detected", False)),
                "stattest_name": info.get("stattest_name"),
                "drift_score": round(float(info["drift_score"]), 6)
                if info.get("drift_score") is not None
                else None,
            }
            for name, info in sorted(by_column.items())
        },
    }
    if target_res is not None:
        summary["target_drift"] = target_res
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Построить отчёт о дрейфе данных (Evidently)")
    parser.add_argument("--reference", default="data/processed/train.csv", help="базовая выборка обучения")
    parser.add_argument("--current", default="data/raw/fresh.csv", help="текущая выборка для сравнения")
    parser.add_argument("--html", default="reports/drift.html", help="путь для HTML-отчёта")
    parser.add_argument("--json", default="reports/drift.json", help="путь для JSON-сводки")
    parser.add_argument("--drift-share", type=float, default=0.3, help="порог доли колонок для dataset_drift")
    args = parser.parse_args()

    params = load_params()
    cols = feature_columns(params)
    ref_path = resolve(args.reference) if not Path(args.reference).is_absolute() else Path(args.reference)
    cur_path = resolve(args.current) if not Path(args.current).is_absolute() else Path(args.current)

    ref_df = pd.read_csv(ref_path)
    cur_df = pd.read_csv(cur_path)

    report = build_report(ref_df, cur_df, cols, drift_share=args.drift_share)
    html_path = resolve(args.html) if not Path(args.html).is_absolute() else Path(args.html)
    json_path = resolve(args.json) if not Path(args.json).is_absolute() else Path(args.json)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    report.save_html(str(html_path))
    summary = summarize(report)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")

    log.info(
        "отчёт о дрейфе готов: dataset_drift=%s доля=%.3f (%d кол.: %s)",
        summary["dataset_drift"],
        summary["share_of_drifted_columns"],
        summary["n_drifted_columns"],
        ", ".join(summary["drifted_columns"]) or "нет",
    )


if __name__ == "__main__":
    main()
