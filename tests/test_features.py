from __future__ import annotations

import numpy as np

from src.config import TARGET
from src.data.prepare import clean
from src.features import build_preprocessor


def test_unknown_category_does_not_crash(params, raw_df, cols):
    df = clean(raw_df)[cols]
    pre = build_preprocessor(params).fit(df)
    unseen = df.head(1).copy()
    unseen.loc[:, "contract_type"] = "lifetime"
    transformed = pre.transform(unseen)
    assert transformed.shape[0] == 1
    assert not np.isnan(transformed).any()


def test_column_order_does_not_matter(params, raw_df, cols):
    df = clean(raw_df)[cols]
    pre = build_preprocessor(params).fit(df)
    shuffled = df.head(10)[list(reversed(cols))]
    np.testing.assert_allclose(pre.transform(df.head(10)), pre.transform(shuffled))


def test_preprocessor_handles_single_row_with_missing_values(params, raw_df, cols):
    df = clean(raw_df)[cols]
    pre = build_preprocessor(params).fit(df)
    row = df.head(1).copy()
    row.loc[:, "total_charges"] = np.nan
    row.loc[:, "contract_type"] = None
    transformed = pre.transform(row)
    assert transformed.shape[0] == 1
    assert not np.isnan(transformed).any()


def test_target_and_id_not_in_features(cols):
    assert TARGET not in cols
    assert "customer_id" not in cols
