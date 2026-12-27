"""Feature engineering shared by the notebook and the Gradio app.

All features for a day D use only data from before D (known at midnight), so nothing leaks from the future.
"""
import numpy as np
import pandas as pd
import holidays
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans

FR_HOLIDAYS = holidays.France(years=range(2006, 2031))
SERIES = ["global_kwh", "sub1_kwh", "sub2_kwh", "sub3_kwh"]

LAG_COLS = [f"lag_{h:02d}" for h in range(24)]    # yesterday, hour 0..23
WEEK_COLS = [f"week_{h:02d}" for h in range(24)]  # same weekday last week, hour 0..23
TARGET_COLS = [f"y_{h:02d}" for h in range(24)]   # day D, hour 0..23
DAILY_NUMERIC = LAG_COLS + WEEK_COLS + ["roll7_mean", "roll7_std", "roll7_max", "yday_total",
                                        "is_weekend", "is_holiday", "month_sin", "month_cos"]
DAILY_FEATURES = DAILY_NUMERIC + ["dayofweek"]

SUB_COLS = ["sub1_kwh", "sub2_kwh", "sub3_kwh"]
HOURLY_NUMERIC = ["hour_sin", "hour_cos", "lag24", "lag168", "roll7_mean", "roll7_std", "yday_total",
                  "sub1_lag24", "sub2_lag24", "sub3_lag24",
                  "is_weekend", "is_holiday", "month_sin", "month_cos"]
HOURLY_FEATURES = HOURLY_NUMERIC + ["hour", "dayofweek"]


def day_matrices(hourly):
    """Turn each hourly series into a table: one row per day, 24 columns (hour 0..23)."""
    mats = {}
    for col in SERIES:
        s = hourly[col]
        mats[col] = pd.DataFrame({"date": s.index.normalize(), "hour": s.index.hour, "v": s.values}
                                 ).pivot(index="date", columns="hour", values="v")
    return mats


def make_daily_features(mats, day):
    """Features to forecast day `day` (a Timestamp at midnight), from data strictly before `day`.

    Returns a dict, or None if the needed past days are missing.
    """
    day = pd.Timestamp(day).normalize()
    g = mats["global_kwh"]
    past = g.loc[day - pd.Timedelta(days=7): day - pd.Timedelta(days=1)]  # the 7 previous days
    if len(past) < 7 or past.isna().any().any():
        return None
    yesterday = past.iloc[-1].to_numpy()
    week_ago = past.iloc[0].to_numpy()  # same weekday as D, one week before
    feats = {f"lag_{h:02d}": yesterday[h] for h in range(24)}
    feats.update({f"week_{h:02d}": week_ago[h] for h in range(24)})
    feats["roll7_mean"] = past.to_numpy().mean()
    feats["roll7_std"] = past.to_numpy().std()
    feats["roll7_max"] = past.to_numpy().max()
    feats["yday_total"] = yesterday.sum()
    feats["dayofweek"] = day.day_of_week
    feats["is_weekend"] = int(day.day_of_week >= 5)
    feats["is_holiday"] = int(day.date() in FR_HOLIDAYS)
    feats["month_sin"] = np.sin(2 * np.pi * (day.month - 1) / 12)
    feats["month_cos"] = np.cos(2 * np.pi * (day.month - 1) / 12)
    return feats


def make_hourly_features(mats, day):
    """24 rows (one per hour of `day`) for the hourly models (level classifier, sub-meters).

    Built from the daily features, so it also uses only data before `day`. Returns None if not available.
    """
    day = pd.Timestamp(day).normalize()
    d = make_daily_features(mats, day)
    if d is None:
        return None
    yday = day - pd.Timedelta(days=1)
    rows = []
    for h in range(24):
        row = {"hour": h,
               "hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
               "lag24": d[f"lag_{h:02d}"],     # same hour yesterday
               "lag168": d[f"week_{h:02d}"]}   # same hour last week
        for k in (1, 2, 3):
            row[f"sub{k}_lag24"] = mats[f"sub{k}_kwh"].loc[yday, h]
        for key in ["roll7_mean", "roll7_std", "yday_total", "dayofweek", "is_weekend", "is_holiday",
                    "month_sin", "month_cos"]:
            row[key] = d[key]
        rows.append(row)
    out = pd.DataFrame(rows, index=day + pd.to_timedelta(range(24), unit="h"))
    return out[HOURLY_FEATURES]


class DayTypeClusterer(BaseEstimator, TransformerMixin):
    """Adds yesterday's *day type* (K-means cluster of its 24-hour load curve) as one-hot columns.

    It sits inside the Pipeline, so K-means is fitted only on the training rows of each
    cross-validation fold: no information from the validation or test days leaks in.
    """

    def __init__(self, n_clusters=4, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=10,
                              random_state=self.random_state).fit(np.asarray(X))
        return self

    def transform(self, X):
        labels = self.kmeans_.predict(np.asarray(X))
        return np.eye(self.n_clusters)[labels]  # one-hot encoding of the cluster label

    def get_feature_names_out(self, input_features=None):
        return np.array([f"daytype_{k}" for k in range(self.n_clusters)])
