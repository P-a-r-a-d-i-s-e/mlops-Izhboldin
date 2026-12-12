from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.config import TARGET
from src.data.generate import generate
from src.data.prepare import clean
from src.train import build_pipeline


def test_more_support_calls_increase_churn_risk(trained_pipeline, raw_df, cols):
    base = clean(raw_df)[cols].head(200).copy()
    calm, angry = base.copy(), base.copy()
    calm.loc[:, "num_support_calls"] = 0
    angry.loc[:, "num_support_calls"] = 8
    assert (
        trained_pipeline.predict_proba(angry)[:, 1].mean() > trained_pipeline.predict_proba(calm)[:, 1].mean()
    )


def test_longer_contract_reduces_churn_risk(trained_pipeline, raw_df, cols):
    base = clean(raw_df)[cols].head(200).copy()
    monthly, two_year = base.copy(), base.copy()
    monthly.loc[:, "contract_type"] = "month-to-month"
    two_year.loc[:, "contract_type"] = "two_year"
    assert (
        trained_pipeline.predict_proba(two_year)[:, 1].mean()
        < trained_pipeline.predict_proba(monthly)[:, 1].mean()
    )


def test_longer_tenure_reduces_churn_risk(trained_pipeline, raw_df, cols):
    """Ловит поломку, при которой стаж клиента инвертирован, обнулён или таргет сдвинут."""
    base = clean(raw_df)[cols].head(200).copy()
    new_clients, loyal_clients = base.copy(), base.copy()
    new_clients.loc[:, "tenure_months"] = 1
    loyal_clients.loc[:, "tenure_months"] = 60
    assert (
        trained_pipeline.predict_proba(loyal_clients)[:, 1].mean()
        < trained_pipeline.predict_proba(new_clients)[:, 1].mean()
    )


def test_probabilities_are_valid(trained_pipeline, raw_df, cols):
    proba = trained_pipeline.predict_proba(clean(raw_df).tail(400)[cols])[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()
    assert proba.std() > 0.01


def test_model_quality_above_floor(trained_pipeline, cols):
    holdout = clean(generate(n=1000, seed=99))
    proba = trained_pipeline.predict_proba(holdout[cols])[:, 1]
    assert roc_auc_score(holdout[TARGET], proba) > 0.70


def test_retraining_is_deterministic(params, raw_df, cols):
    df = clean(raw_df)
    p1 = build_pipeline(params).fit(df[cols], df[TARGET])
    p2 = build_pipeline(params).fit(df[cols], df[TARGET])
    sample = df[cols].head(100)
    np.testing.assert_allclose(p1.predict_proba(sample), p2.predict_proba(sample))


def test_prediction_is_row_independent(trained_pipeline, raw_df, cols):
    x = clean(raw_df).tail(400)[cols]
    p_single = trained_pipeline.predict_proba(x.head(1))[:, 1][0]
    p_batch = trained_pipeline.predict_proba(x.head(50))[:, 1][0]
    assert abs(p_single - p_batch) < 1e-9


def test_duplicate_row_does_not_change_prediction(trained_pipeline, raw_df, cols):
    row = clean(raw_df)[cols].head(1)
    doubled = pd.concat([row, row], ignore_index=True)
    proba = trained_pipeline.predict_proba(doubled)[:, 1]
    assert abs(proba[0] - proba[1]) < 1e-12


def test_extra_unknown_column_does_not_change_prediction(trained_pipeline, raw_df, cols):
    sample = clean(raw_df)[cols].head(20)
    with_extra = sample.copy()
    with_extra["unexpected_field"] = 999
    np.testing.assert_allclose(
        trained_pipeline.predict_proba(sample),
        trained_pipeline.predict_proba(with_extra),
    )


def test_single_row_prediction(trained_pipeline, raw_df, cols):
    row = clean(raw_df)[cols].head(1)
    proba = trained_pipeline.predict_proba(row)
    assert proba.shape == (1, 2)
    assert abs(proba[0].sum() - 1.0) < 1e-9


@pytest.mark.slow
def test_batch_inference_is_fast_enough(trained_pipeline, raw_df, cols):
    batch = clean(raw_df)[cols].sample(1000, replace=True, random_state=0)
    start = time.perf_counter()
    trained_pipeline.predict_proba(batch)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"инференс 1000 строк занял {elapsed:.2f} с"
