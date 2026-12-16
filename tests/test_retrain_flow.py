from __future__ import annotations

import json
from pathlib import Path

import httpx
import joblib

from src.data.generate import generate
from src.flows import retrain as retrain_mod


def test_validate_fresh_data_safety_guardrails(tmp_path):
    small_df = generate(n=200, seed=1)
    small_csv = tmp_path / "small.csv"
    small_df.to_csv(small_csv, index=False)
    res_small = retrain_mod.validate_fresh_data.fn(str(small_csv), min_rows=1000)
    assert res_small["ok"] is False
    assert "мало строк" in res_small["reason"]

    corrupt_df = generate(n=1200, seed=2)
    corrupt_df.loc[:200, "monthly_charges"] = None
    corrupt_csv = tmp_path / "corrupt.csv"
    corrupt_df.to_csv(corrupt_csv, index=False)
    res_corrupt = retrain_mod.validate_fresh_data.fn(str(corrupt_csv), min_rows=1000, max_missing_share=0.05)
    assert res_corrupt["ok"] is False
    assert "пропусков" in res_corrupt["reason"]

    ok_df = generate(n=1200, seed=3)
    ok_csv = tmp_path / "ok.csv"
    ok_df.to_csv(ok_csv, index=False)
    res_ok = retrain_mod.validate_fresh_data.fn(str(ok_csv), min_rows=1000, max_missing_share=0.05)
    assert res_ok["ok"] is True
    assert res_ok["n_rows"] == 1200


def test_retrain_flow_outcomes_and_jsonl_log(tmp_path, monkeypatch):
    log_file = tmp_path / "retrain_log.jsonl"
    orig_resolve = retrain_mod.resolve

    def fake_resolve(rel: str | Path) -> Path:
        if str(rel) == "reports/retrain_log.jsonl":
            return log_file
        return orig_resolve(rel)

    monkeypatch.setattr(retrain_mod, "resolve", fake_resolve)

    promoted_calls: list[dict] = []
    monkeypatch.setattr(
        retrain_mod,
        "promote_and_reload",
        lambda metrics, service_url: promoted_calls.append(metrics),
    )

    fresh_csv = tmp_path / "fresh.csv"
    generate(n=1200, seed=10, drift=True).to_csv(fresh_csv, index=False)

    # 1) unsafe data -> skipped
    tiny_csv = tmp_path / "tiny.csv"
    generate(n=100, seed=11).to_csv(tiny_csv, index=False)
    out_unsafe = retrain_mod.retrain_flow(current_csv=str(tiny_csv), generate_fresh=False, use_canary=False)
    assert out_unsafe == "skipped"

    # 2) no drift -> skipped
    monkeypatch.setattr(
        retrain_mod,
        "check_drift",
        lambda _csv: {"dataset_drift": False, "share_of_drifted_columns": 0.0, "drifted_columns": []},
    )
    out_nodrift = retrain_mod.retrain_flow(current_csv=str(fresh_csv), generate_fresh=False, use_canary=False)
    assert out_nodrift == "skipped"

    # 3) drift + insufficient gain -> rejected (прод не трогается)
    monkeypatch.setattr(
        retrain_mod,
        "check_drift",
        lambda _csv: {
            "dataset_drift": True,
            "n_drifted_columns": 3,
            "share_of_drifted_columns": 0.3,
            "drifted_columns": ["monthly_charges", "num_support_calls", "internet_service"],
        },
    )
    monkeypatch.setattr(
        retrain_mod,
        "retrain",
        lambda _csv: {
            "roc_auc": 0.802,
            "old_roc_auc": 0.801,
            "pr_auc": 0.55,
            "f1": 0.54,
            "gate_ok": True,
            "failed_segments": [],
            "candidate_path": str(tmp_path / "canary.joblib"),
        },
    )
    out_rejected = retrain_mod.retrain_flow(
        current_csv=str(fresh_csv), generate_fresh=False, min_gain=0.5, use_canary=False
    )
    assert out_rejected == "rejected"
    assert len(promoted_calls) == 0

    # 4) canary failed -> rejected + rollback
    monkeypatch.setattr(
        retrain_mod,
        "retrain",
        lambda _csv: {
            "roc_auc": 0.82,
            "old_roc_auc": 0.79,
            "pr_auc": 0.60,
            "f1": 0.58,
            "gate_ok": True,
            "failed_segments": [],
            "candidate_path": str(tmp_path / "canary.joblib"),
        },
    )
    monkeypatch.setattr(
        retrain_mod,
        "run_canary_stage",
        lambda *args, **kwargs: {"checked": True, "passed": False, "reason": "canary_error_rate=0.250"},
    )
    out_canary_fail = retrain_mod.retrain_flow(
        current_csv=str(fresh_csv), generate_fresh=False, min_gain=0.005, use_canary=True
    )
    assert out_canary_fail == "rejected"
    assert len(promoted_calls) == 0

    # 5) sufficient gain + canary ok -> promoted
    monkeypatch.setattr(
        retrain_mod,
        "run_canary_stage",
        lambda *args, **kwargs: {"checked": True, "passed": True, "reason": "ok", "canary_requests": 20},
    )
    out_promoted = retrain_mod.retrain_flow(
        current_csv=str(fresh_csv), generate_fresh=False, min_gain=0.005, use_canary=True
    )
    assert out_promoted == "promoted"
    assert len(promoted_calls) == 1

    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert [row["outcome"] for row in lines] == [
        "skipped",
        "skipped",
        "rejected",
        "rejected",
        "promoted",
    ]
    assert lines[1]["reason"] == "no_drift"
    assert lines[2]["reason"] == "insufficient_gain"
    assert lines[3]["reason"] == "canary_error_rate=0.250"
    assert lines[4]["reason"] == "ok"


def test_retrain_task_compares_old_and_candidate_on_same_test(tmp_path, monkeypatch, trained_pipeline):
    canary_path = tmp_path / "canary.joblib"
    prod_model_path = tmp_path / "prod.joblib"
    prod_metrics_path = tmp_path / "production_metrics.json"
    fresh_csv = tmp_path / "fresh.csv"
    generate(n=2000, seed=42, drift=True).to_csv(fresh_csv, index=False)
    joblib.dump(trained_pipeline, prod_model_path)

    orig_resolve = retrain_mod.resolve

    def fake_resolve(rel: str | Path) -> Path:
        s = str(rel)
        if s == "models/canary.joblib":
            return canary_path
        if s == "models/model.joblib":
            return prod_model_path
        if s == "reports/production_metrics.json":
            return prod_metrics_path
        return orig_resolve(rel)

    monkeypatch.setattr(retrain_mod, "resolve", fake_resolve)

    # Пустой / отсутствующий production_metrics.json -> old_roc_auc == 0.0 (первый промоут)
    res_first = retrain_mod.retrain.fn(str(fresh_csv))
    assert res_first["old_roc_auc"] == 0.0
    assert res_first["roc_auc"] > 0.70
    assert canary_path.exists()

    # Непустой production_metrics.json -> честное сравнение на том же fresh_test
    prod_metrics_path.write_text('{"roc_auc": 0.79}\n', encoding="utf-8")
    res_second = retrain_mod.retrain.fn(str(fresh_csv))
    assert res_second["old_roc_auc"] > 0.70
    assert res_second["roc_auc"] == res_first["roc_auc"]


def test_canary_stage_rolls_back_on_error_spike(monkeypatch):
    posted: list[tuple[str, dict]] = []
    metrics_calls = {"n": 0}

    class FakeResp:
        def __init__(self, text: str = "", body: dict | None = None):
            self.text = text
            self._body = body or {}

        def json(self):
            return self._body

        def raise_for_status(self):
            return None

    def fake_get(url: str, timeout: float = 5.0):
        metrics_calls["n"] += 1
        if metrics_calls["n"] == 1:
            return FakeResp(
                text='prediction_requests_total{endpoint="predict",status="ok",variant="canary"} 10.0\n'
                'prediction_requests_total{endpoint="predict",status="error",variant="canary"} 0.0\n'
            )
        return FakeResp(
            text='prediction_requests_total{endpoint="predict",status="ok",variant="canary"} 15.0\n'
            'prediction_requests_total{endpoint="predict",status="error",variant="canary"} 5.0\n'
        )

    def fake_post(url: str, json: dict, timeout: float = 10.0):
        posted.append((url, json))
        return FakeResp(body={"canary_share": json["share"], "canary_loaded": True, "canary_version": "c"})

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(httpx, "post", fake_post)

    res = retrain_mod.run_canary_stage.fn("http://localhost:8000", canary_share=0.05, wait_seconds=0)
    assert res["checked"] is True
    assert res["passed"] is False
    assert posted[0][1] == {"share": 0.05}
    assert posted[-1][1] == {"share": 0.0}
