from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import TARGET, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    missing_total = result["total_charges"].isna()
    if missing_total.any():
        result.loc[missing_total, "total_charges"] = (
            result.loc[missing_total, "monthly_charges"]
            * result.loc[missing_total, "tenure_months"]
        )
    return result


def log_split(name: str, df: pd.DataFrame) -> None:
    log.info("%s: rows=%d churn_rate=%.4f", name, len(df), df[TARGET].mean())


def main() -> None:
    params = load_params()
    d = params["data"]
    seed = params["seed"]

    raw = pd.read_csv(resolve(d["raw_path"]))
    df = clean(raw)

    train_val, test = train_test_split(
        df,
        test_size=d["test_size"],
        random_state=seed,
        stratify=df[TARGET],
    )
    val_ratio = d["val_size"] / (1.0 - d["test_size"])
    train, val = train_test_split(
        train_val,
        test_size=val_ratio,
        random_state=seed,
        stratify=train_val[TARGET],
    )

    out_dir = resolve(d["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    val.to_csv(out_dir / "val.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)

    log_split("train", train)
    log_split("val", val)
    log_split("test", test)


if __name__ == "__main__":
    main()
