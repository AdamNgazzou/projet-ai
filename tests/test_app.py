"""Contract tests for the Gradio app in hf_space/ (needs model.joblib, produced by the notebook)."""
import numpy as np
import pandas as pd
import pytest

app = pytest.importorskip("app")


@pytest.mark.parametrize("date", ["2010-02-10", "2010-05-16", "2010-08-15"])
def test_predict_day_contract(date):
    summary, fig, table, fig2 = app.predict_day(date)
    assert len(table) == 24
    assert (table["low 5% (kWh)"] <= table["high 95% (kWh)"]).all()
    assert (table["forecast (kWh)"] >= 0).all()
    assert set(table["level"]) <= set(app.LEVELS)
    assert "actual (kWh)" in table.columns  # these days are in the data
    assert "Forecast total" in summary


def test_forecast_band_and_shares():
    r = app.forecast_day(pd.Timestamp("2010-03-10"))
    assert r["subs"].shape == (24, 3)
    assert (r["subs"] >= 0).all()
    assert (r["low"] <= r["high"]).all()


def test_day_after_data_end_is_a_true_forecast():
    summary, _, table, _ = app.predict_day(str(app.LAST_DAY.date()))
    assert "actual (kWh)" not in table.columns
    assert "after the end of the data" in summary


@pytest.mark.parametrize("bad", ["2001-01-01", "2030-01-01", "not a date"])
def test_bad_dates_give_a_clear_error(bad):
    import gradio as gr
    with pytest.raises(gr.Error):
        app.predict_day(bad)


def test_test_score_beats_naive_baseline():
    s = app.bundle["scores"]
    assert s["forecast_test_mae"] < s["naive_test_mae"]
    assert 0.80 <= s["interval_coverage"] <= 0.97
