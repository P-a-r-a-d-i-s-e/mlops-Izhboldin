from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TARGET, feature_columns
from src.data.generate import generate
from src.data.prepare import clean
from src.evaluate import check_segment_gate, compute_segment_metrics
from src.monitoring.drift import build_report, summarize


def test_drift_report_no_drift_on_same_distribution(params):
    cols = feature_columns(params)
    ref = clean(generate(n=1500, seed=42, drift=False))
    cur = clean(generate(n=1500, seed=99, drift=False))

    report = build_report(ref, cur, cols, drift_share=0.3)
    summary = summarize(report)

    assert summary["dataset_drift"] is False
    assert summary["n_drifted_columns"] == 0
    assert summary["drifted_columns"] == []


def test_drift_report_detects_drifted_features(params):
    cols = feature_columns(params)
    ref = clean(generate(n=1500, seed=42, drift=False))
    cur = clean(generate(n=1500, seed=1042, drift=True))

    report = build_report(ref, cur, cols, drift_share=0.3)
    summary = summarize(report)

    assert summary["dataset_drift"] is True
    assert summary["n_drifted_columns"] >= 3
    assert "monthly_charges" in summary["drifted_columns"]
    assert "num_support_calls" in summary["drifted_columns"]
    assert "target_drift" in summary


def test_segment_metrics_and_gate_detect_degraded_segment(trained_pipeline, raw_df, params):
    cols = feature_columns(params)
    df = clean(raw_df)
    proba = trained_pipeline.predict_proba(df[cols])[:, 1]
    segments = compute_segment_metrics(df, proba, overall_auc=0.80)

    splits = {s["split"] for s in segments}
    assert splits == {"contract_type", "internet_service", "tenure_bucket"}
    assert check_segment_gate(segments, min_roc_auc_segment=0.50, min_segment_size=200) == []

    broken = [
        {
            "split": "internet_service",
            "segment": "fiber",
            "size": 300,
            "roc_auc": 0.62,
            "diff_vs_overall": -0.18,
        },
        {
            "split": "internet_service",
            "segment": "none",
            "size": 120,
            "roc_auc": 0.61,
            "diff_vs_overall": -0.19,
        },
    ]
    failed = check_segment_gate(broken, min_roc_auc_segment=0.70, min_segment_size=200)
    assert len(failed) == 1
    assert failed[0]["segment"] == "fiber"


def test_compute_segment_metrics_skips_single_class_segment(params):
    df = pd.DataFrame(
        {
            "tenure_months": [3, 6, 20, 40],
            "contract_type": ["month-to-month", "month-to-month", "one_year", "two_year"],
            "internet_service": ["fiber", "fiber", "dsl", "none"],
            TARGET: [0, 0, 1, 0],
        }
    )
    proba = np.array([0.2, 0.3, 0.8, 0.1])
    rows = compute_segment_metrics(df, proba, overall_auc=0.8)
    assert rows == []
