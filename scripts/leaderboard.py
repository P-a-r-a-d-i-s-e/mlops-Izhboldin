from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient


def get_champion_run_id(client: MlflowClient, model_name: str, alias: str = "champion") -> str | None:
    try:
        mv = client.get_model_version_by_alias(model_name, alias)
        return mv.run_id
    except Exception:
        pass
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
    except Exception:
        return None
    if not versions:
        return None
    for v in versions:
        if getattr(v, "current_stage", "") == "Production":
            return v.run_id
    latest = max(versions, key=lambda v: int(v.version))
    return latest.run_id


def format_params(row: Any, model_name: str) -> str:
    prefix = f"params.{model_name}."
    parts = []
    for col in sorted(row.index):
        if col.startswith(prefix):
            val = row[col]
            if val is not None and str(val) != "nan":
                parts.append(f"{col[len(prefix) :]}={val}")
    return ", ".join(parts) if parts else "—"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from src.config import load_params, resolve

    params = load_params()
    cfg = params["mlflow"]
    alias = params.get("service", {}).get("model_alias", "champion")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", cfg["tracking_uri"])
    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient(tracking_uri=tracking_uri)
    champion_run_id = get_champion_run_id(client, cfg["registered_model_name"], alias)

    runs = mlflow.search_runs(
        experiment_names=[cfg["experiment_name"]],
        order_by=["metrics.roc_auc DESC"],
        max_results=5,
    )

    lines = [
        "# Лидерборд экспериментов (MLflow)",
        "",
        "| Чемпион | Run ID | Модель | Параметры | ROC-AUC | PR-AUC | F1 | git_sha | data_md5 | Дата |",
        "|---|---|---|---|---:|---:|---:|---|---|---|",
    ]

    for idx, (_, row) in enumerate(runs.iterrows()):
        run_id = str(row.get("run_id", "—"))
        is_champion = champion_run_id == run_id if champion_run_id else idx == 0
        champ_mark = "champion" if is_champion else "—"
        model_name = str(row.get("params.model") or "—")
        param_str = format_params(row, model_name) if model_name != "—" else "—"
        roc_auc = (
            f"{float(row['metrics.roc_auc']):.6f}"
            if "metrics.roc_auc" in row and str(row["metrics.roc_auc"]) != "nan"
            else "—"
        )
        pr_auc = (
            f"{float(row['metrics.pr_auc']):.6f}"
            if "metrics.pr_auc" in row and str(row["metrics.pr_auc"]) != "nan"
            else "—"
        )
        f1 = (
            f"{float(row['metrics.f1']):.6f}"
            if "metrics.f1" in row and str(row["metrics.f1"]) != "nan"
            else "—"
        )
        git_tag = row.get("tags.git_sha")
        git_sha_val = str(git_tag) if git_tag and str(git_tag) != "nan" else "—"
        data_tag = row.get("tags.data_md5")
        data_md5_val = str(data_tag)[:8] if data_tag and str(data_tag) != "nan" else "—"
        start_time = str(row.get("start_time", "—"))[:19]
        lines.append(
            f"| {champ_mark} | `{run_id[:8]}` | `{model_name}` | `{param_str}` | {roc_auc} | {pr_auc} | {f1} | `{git_sha_val}` | `{data_md5_val}` | {start_time} |"
        )

    out_path = resolve("reports/LEADERBOARD.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
