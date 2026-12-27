"""Leakage and alignment tests for hf_space/features.py (written by the notebook)."""
import numpy as np
import pandas as pd
import pytest

from features import day_matrices, make_daily_features, make_hourly_features, DayTypeClusterer, LAG_COLS


@pytest.fixture
def hourly():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2008-01-01", periods=30 * 24, freq="h")
    data = {c: rng.uniform(0.1, 3.0, len(idx)) for c in ["global_kwh", "sub1_kwh", "sub2_kwh", "sub3_kwh"]}
    return pd.DataFrame(data, index=idx)


DAY = pd.Timestamp("2008-01-15")


def test_daily_features_ignore_the_future(hourly):
    before = make_daily_features(day_matrices(hourly), DAY)
    changed = hourly.copy()
    changed.loc[DAY:] *= 10  # change day D and everything after it
    after = make_daily_features(day_matrices(changed), DAY)
    assert before == after


def test_hourly_features_ignore_the_future(hourly):
    before = make_hourly_features(day_matrices(hourly), DAY)
    changed = hourly.copy()
    changed.loc[DAY:] *= 10
    after = make_hourly_features(day_matrices(changed), DAY)
    pd.testing.assert_frame_equal(before, after)


def test_lags_point_at_yesterday_and_last_week(hourly):
    f = make_daily_features(day_matrices(hourly), DAY)
    assert f["lag_05"] == hourly.loc["2008-01-14 05:00", "global_kwh"]
    assert f["week_05"] == hourly.loc["2008-01-08 05:00", "global_kwh"]
    assert f["yday_total"] == pytest.approx(hourly.loc["2008-01-14", "global_kwh"].sum())
    assert f["dayofweek"] == DAY.day_of_week


def test_hourly_features_have_24_rows_for_the_day(hourly):
    h = make_hourly_features(day_matrices(hourly), DAY)
    assert len(h) == 24
    assert h.index[0] == DAY and h.index[-1] == DAY + pd.Timedelta(hours=23)
    assert h.loc[DAY + pd.Timedelta(hours=7), "lag24"] == hourly.loc["2008-01-14 07:00", "global_kwh"]


def test_gap_in_past_week_gives_none(hourly):
    gappy = hourly.copy()
    gappy.loc["2008-01-12 10:00":"2008-01-12 18:00"] = np.nan
    assert make_daily_features(day_matrices(gappy), DAY) is None
    assert make_hourly_features(day_matrices(gappy), DAY) is None


def test_first_week_has_no_features(hourly):
    assert make_daily_features(day_matrices(hourly), pd.Timestamp("2008-01-05")) is None


def test_day_type_clusterer_one_hot():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.uniform(0, 3, (60, 24)), columns=LAG_COLS)
    out = DayTypeClusterer(n_clusters=3).fit(X).transform(X)
    assert out.shape == (60, 3)
    assert (out.sum(axis=1) == 1).all()
