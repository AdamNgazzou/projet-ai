"""Gradio app: day-ahead (next 24 hours) electricity forecast for one household.

Data: UCI Individual Household Electric Power Consumption (id 235), CC BY 4.0.
Pick a day: the app builds the features from the days before it and shows the forecast with its
90% uncertainty band, the predicted consumption level of each hour and the share of each sub-meter.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

from features import day_matrices, make_daily_features, make_hourly_features

HERE = Path(__file__).parent
bundle = joblib.load(HERE / "model.joblib")
history = pd.read_csv(HERE / "history_hourly.csv", index_col=0, parse_dates=True)
mats = day_matrices(history)
FIRST_DAY = mats["global_kwh"].index[7]                          # needs one week of history
LAST_DAY = mats["global_kwh"].index[-1] + pd.Timedelta(days=1)   # the day after the data ends
LEVELS = bundle["level_names"]
LEVEL_COLORS = {"Low": "#2ca02c", "Medium": "#bcbd22", "High": "#ff7f0e", "Peak": "#d62728"}


def forecast_day(day):
    """All predictions for one day, as a dict of 24-value arrays."""
    feats = make_daily_features(mats, day)
    if feats is None:
        raise gr.Error("Not enough complete history before this day (the meter had a long gap). Try another day.")
    X = pd.DataFrame([feats])
    point = bundle["forecaster"].predict(X)[0].clip(min=0)
    q = np.sort(np.stack([bundle["quantile_models"][a].predict(X)[0] for a in (0.05, 0.5, 0.95)]), axis=0)
    Xh = make_hourly_features(mats, day)
    clf = bundle["level_classifier"]
    level_idx = clf.predict(Xh)
    subs = bundle["submeter_model"].predict(Xh).clip(min=0)   # (24, 3): kitchen, laundry, heater + AC
    actual = None
    if day in mats["global_kwh"].index and not mats["global_kwh"].loc[day].isna().any():
        actual = mats["global_kwh"].loc[day].to_numpy()
    return {"point": point, "low": q[0].clip(min=0), "high": q[2], "levels": [LEVELS[i] for i in level_idx],
            "subs": subs, "actual": actual}


def predict_day(date_text):
    try:
        day = pd.Timestamp(str(date_text).strip()).normalize()
    except ValueError:
        raise gr.Error("Please write the date as YYYY-MM-DD, for example 2010-06-15.")
    if not FIRST_DAY <= day <= LAST_DAY:
        raise gr.Error(f"Choose a day between {FIRST_DAY.date()} and {LAST_DAY.date()}.")
    r = forecast_day(day)
    hours = np.arange(24)

    # 1) Forecast with its uncertainty band
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.fill_between(hours, r["low"], r["high"], color="tab:blue", alpha=0.2, label="90% interval")
    ax.plot(hours, r["point"], color="tab:blue", lw=2, label="forecast")
    ax.scatter(hours, r["point"], c=[LEVEL_COLORS[lv] for lv in r["levels"]], zorder=3, s=40,
               label="predicted level (colour)")
    if r["actual"] is not None:
        ax.plot(hours, r["actual"], "k--", lw=1.2, label="actual (from the dataset)")
    ax.set_xticks(hours)
    ax.set_xlabel("hour of the day")
    ax.set_ylabel("kWh in the hour")
    ax.set_title(f"Forecast for {day.date()} ({day.day_name()})")
    ax.legend(loc="upper left")
    fig.tight_layout()

    # 2) Hour-by-hour table
    table = pd.DataFrame({"hour": [f"{h:02d}:00" for h in hours], "forecast (kWh)": r["point"].round(3),
                          "low 5% (kWh)": r["low"].round(3), "high 95% (kWh)": r["high"].round(3),
                          "level": r["levels"]})
    if r["actual"] is not None:
        table["actual (kWh)"] = r["actual"].round(3)

    # 3) Share of each sub-meter over the day
    sub_total = r["subs"].sum(axis=0)
    total = max(r["point"].sum(), sub_total.sum())
    parts = np.append(sub_total, total - sub_total.sum())
    fig2, ax2 = plt.subplots(figsize=(5, 4.2))
    ax2.pie(parts, labels=["Kitchen", "Laundry", "Water heater + AC", "Other"], autopct="%1.0f%%",
            startangle=90, colors=["#8c564b", "#9467bd", "#17becf", "#c7c7c7"])
    ax2.set_title("Predicted share of the day's energy")
    fig2.tight_layout()

    peak_h = int(np.argmax(r["point"]))
    summary = (f"### {day.strftime('%A %d %B %Y')}\n"
               f"- Forecast total: **{r['point'].sum():.1f} kWh**\n"
               f"- Peak hour: **{peak_h:02d}:00** ({r['point'][peak_h]:.2f} kWh, level {r['levels'][peak_h]})\n")
    if r["actual"] is not None:
        inside = int(((r["actual"] >= r["low"]) & (r["actual"] <= r["high"])).sum())
        summary += (f"- Actual total: {r['actual'].sum():.1f} kWh · mean absolute error of this forecast: "
                    f"{np.abs(r['actual'] - r['point']).mean():.3f} kWh/hour\n"
                    f"- Hours where the actual value is inside the 90% band: **{inside}/24**\n")
    else:
        summary += "- This day is after the end of the data: a true forecast, no actual values to compare.\n"
    plt.close("all")
    return summary, fig, table, fig2


with gr.Blocks(title="Household energy forecast") as demo:
    gr.Markdown(
        "# Household electricity: next-24-hours forecast\n"
        f"Day-ahead forecast for one house near Paris (UCI dataset, Dec 2006 – Nov 2010). Pick a day between "
        f"**{FIRST_DAY.date()}** and **{LAST_DAY.date()}**. Days in 2010 were never seen during training. "
        f"Models: forecast = {bundle['forecaster_name']}, band = LightGBM quantile regression, "
        f"level = {bundle['classifier_name']}, sub-meters = {bundle['submeter_name']}.")
    with gr.Row():
        date_in = gr.Textbox(label="Day to forecast (YYYY-MM-DD)", value="2010-06-15")
        run = gr.Button("Forecast", variant="primary")
    summary_out = gr.Markdown()
    with gr.Row():
        plot_out = gr.Plot(label="24-hour forecast")
        share_out = gr.Plot(label="Sub-meter shares")
    table_out = gr.Dataframe(label="Hour by hour")
    gr.Examples([["2010-02-10"], ["2010-05-16"], ["2010-08-15"], ["2010-11-26"]], inputs=date_in)
    run.click(predict_day, inputs=date_in, outputs=[summary_out, plot_out, table_out, share_out])

if __name__ == "__main__":
    demo.launch()
