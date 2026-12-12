from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import TARGET, feature_columns
from src.data.generate import generate
from src.data.prepare import clean
from src.data.validate import CHECKS


def test_schema_is_complete(raw_df, params):
    missing = set(feature_columns(params) + [TARGET]) - set(raw_df.columns)
    assert not missing, f"в датасете нет колонок: {missing}"


def test_target_is_not_degenerate(raw_df):
    rate = raw_df[TARGET].mean()
    assert 0.05 < rate < 0.60, f"подозрительный churn rate: {rate:.3f}"


def test_generation_is_reproducible():
    a = generate(n=500, seed=123)
    b = generate(n=500, seed=123)
    pd.testing.assert_frame_equal(a, b)


def test_feature_ranges(raw_df):
    assert raw_df["tenure_months"].between(1, 72).all()
    assert raw_df["monthly_charges"].between(15.0, 180.0).all()
    assert (raw_df["num_support_calls"] >= 0).all()
    assert (raw_df["avg_monthly_gb"] >= 0).all()


def test_clean_fills_missing_total_charges(raw_df):
    assert raw_df["total_charges"].isna().any()
    cleaned = clean(raw_df)
    assert len(cleaned) == len(raw_df)
    assert not cleaned["total_charges"].isna().any()


def test_no_duplicate_customer_ids(raw_df):
    assert not raw_df["customer_id"].duplicated().any()


def test_stratified_split_is_deterministic(params, raw_df):
    df = clean(raw_df)
    seed = params["seed"]
    test_size = params["data"]["test_size"]
    tr1, te1 = train_test_split(df, test_size=test_size, random_state=seed, stratify=df[TARGET])
    tr2, te2 = train_test_split(df, test_size=test_size, random_state=seed, stratify=df[TARGET])
    pd.testing.assert_frame_equal(tr1, tr2)
    pd.testing.assert_frame_equal(te1, te2)
    assert abs(tr1[TARGET].mean() - te1[TARGET].mean()) < 0.01


def test_validation_checks_pass_and_catch_bad_data(params, raw_df):
    df = clean(raw_df)
    cfg = {**params["validate"], "min_rows": 100}
    assert all(fn(df, cfg) for fn in CHECKS.values())
    bad = df.copy()
    bad.loc[0, "tenure_months"] = 999
    assert not CHECKS["tenure_range"](bad, cfg)
