from __future__ import annotations

import json
import sys
from typing import Any, Callable

import pandas as pd

from src.config import TARGET, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()

CheckFn = Callable[[pd.DataFrame, dict[str, Any]], bool]

CHECKS: dict[str, CheckFn] = {
    "min_rows": lambda df, p: len(df) >= int(p["min_rows"]),
    "max_missing_share": lambda df, p: float(df.isna().mean().max()) <= float(p["max_missing_share"]),
    "target_rate": lambda df, p: (
        float(p["target_rate"][0]) < float(df[TARGET].mean()) < float(p["target_rate"][1])
    ),
    "no_duplicate_customer_id": lambda df, p: not bool(df["customer_id"].duplicated().any()),
    "tenure_range": lambda df, p: bool(df["tenure_months"].between(0, 200).all()),
}


def main() -> None:
    params = load_params()
    val_cfg = params["validate"]
    train_path = resolve(params["data"]["processed_dir"]) / "train.csv"
    df = pd.read_csv(train_path)

    results = {name: bool(fn(df, val_cfg)) for name, fn in CHECKS.items()}
    passed = all(results.values())

    report = {
        "passed": passed,
        "rows": int(len(df)),
        "max_missing_share": round(float(df.isna().mean().max()), 6),
        "target_rate": round(float(df[TARGET].mean()), 6),
        "checks": results,
    }

    report_path = resolve("reports/validation.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")

    for name, ok in results.items():
        log.info("check=%s status=%s", name, "PASS" if ok else "FAIL")

    if not passed:
        failed = [name for name, ok in results.items() if not ok]
        log.error("validation failed: %s", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
