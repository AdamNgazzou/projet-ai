# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Energy Demand Forecasting: 24-hour household electricity forecast
#
# **Machine Learning · Bachelor 3 · Advanced Track, Project 2** (Dr. Asma Mansour, Horizon University)
#
# **Team:** Adam Ngazzou, Yassine Layouni
#
# **Short description.** We forecast the electricity consumption of one household for the next 24 hours
# (day-ahead, to help plan production), with a 90% uncertainty band. We also classify each hour's
# consumption level (Low / Medium / High / Peak) and predict the 3 sub-meters (kitchen, laundry,
# water heater + AC). Many classical ML models are compared, tuned with time-based cross-validation,
# explained with SHAP, and the best ones are deployed in a Gradio app.
#
# - **Dataset:** Individual Household Electric Power Consumption, UCI Machine Learning Repository (id 235),
#   G. Hebrail & A. Berard, CC BY 4.0: https://archive.ics.uci.edu/dataset/235
# - **Live app (Hugging Face Spaces):** https://huggingface.co/spaces/AdamNgazzou/energy_forecasting
#
# **Runs on a CPU** (Colab free tier or a laptop) in about 10–15 minutes. Run all cells from top to bottom.
#
# ## Contents
# 1. Setup
# 2. Data: loading, cleaning, hourly resampling, exploration
# 3. Feature engineering and time-based split
# 4. Unsupervised learning: day types and abnormal days
# 5. Task A: 24-hour forecast (many models, tuning, results table)
# 6. Prediction intervals with quantile regression (LightGBM)
# 7. Task B: hourly consumption level classification
# 8. Task C: multi-output regression of the 3 sub-meters
# 9. Explainability (SHAP and permutation importance)
# 10. Global results table
# 11. Saving the models and building the Gradio app
# 12. Conclusion

# %% [markdown]
# ## 1. Setup

# %%
# On Colab, install the two libraries that are not pre-installed (already present locally: nothing happens).
# %pip install -q holidays gradio

# %%
import os
import sys
import time
import random
import warnings
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 50)
sns.set_theme(style="whitegrid")

# Fixed random seed everywhere, so every run gives the same results
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

# Folder for the files we upload to Hugging Face Spaces (app.py, features.py, model, ...)
SPACE_DIR = Path("hf_space")
SPACE_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(SPACE_DIR))  # so we can `import features` from it

NOTEBOOK_START = time.time()

# %% [markdown]
# ## 2. Data
#
# ### 2.1 Loading
# The file has ~2 million rows, one per minute, from December 2006 to November 2010.
# Missing values are written as `?`. We download the zip once and read it with pandas
# (float32 to save memory). The `ucimlrepo` package (id 235) gives the same data.

# %%
DATA_URL = ("https://archive.ics.uci.edu/static/public/235/"
            "individual+household+electric+power+consumption.zip")
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
ZIP_PATH = DATA_DIR / "household_power_consumption.zip"

if not ZIP_PATH.exists():
    print("Downloading the dataset (20 MB)...")
    urllib.request.urlretrieve(DATA_URL, ZIP_PATH)

numeric_cols = ["Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity",
                "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
raw = pd.read_csv(ZIP_PATH, sep=";", na_values="?",
                  dtype={c: "float32" for c in numeric_cols})
raw.index = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S")
raw = raw.drop(columns=["Date", "Time"])

print(raw.shape)
print("From", raw.index.min(), "to", raw.index.max())
raw.head()

# %% [markdown]
# Column meanings (from the UCI page):
# - `Global_active_power`: household global active power, **kW** (minute average)
# - `Sub_metering_1`: kitchen (dishwasher, oven, microwave), **Wh** of active energy in the minute
# - `Sub_metering_2`: laundry room (washing machine, tumble drier, fridge, light)
# - `Sub_metering_3`: electric water heater and air conditioner
#
# ### 2.2 Missing values

# %%
missing_share = raw.isna().mean() * 100
print("Share of missing minutes per column (%):")
print(missing_share.round(2))

# %% [markdown]
# About 1.25% of the minutes are missing, and all columns are missing together (the meter was off).
#
# ### 2.3 Hourly resampling
# We forecast **hourly** consumption. For each hour:
# - `global_kwh` = mean of the active power in kW over the hour = **energy in kWh** for that hour
# - `subX_kwh` = mean Wh per minute × 60 / 1000 = **kWh** for that hour (a mean instead of a sum,
#   so a few missing minutes do not bias the total)
# - an hour with fewer than 30 measured minutes is set to missing.

# %%
counts = raw["Global_active_power"].resample("h").count()
hourly = pd.DataFrame({
    "global_kwh": raw["Global_active_power"].resample("h").mean(),
    "sub1_kwh": raw["Sub_metering_1"].resample("h").mean() * 60 / 1000,
    "sub2_kwh": raw["Sub_metering_2"].resample("h").mean() * 60 / 1000,
    "sub3_kwh": raw["Sub_metering_3"].resample("h").mean() * 60 / 1000,
}).astype("float64")
hourly[counts < 30] = np.nan

# Keep only full days: the first day starts at 17:24 and the last day ends at 21:02
hourly = hourly.loc["2006-12-17":"2010-11-25"]
del raw  # free memory (about 300 MB)

print("Missing hours before filling:", int(hourly["global_kwh"].isna().sum()), "of", len(hourly))

# Short gaps (up to 3 hours) are filled by time interpolation. Longer gaps stay missing:
# the days that contain them are later skipped (never invented).
hourly = hourly.interpolate(method="time", limit=3, limit_area="inside")
print("Missing hours after filling short gaps:", int(hourly["global_kwh"].isna().sum()))

# "Other" = everything not measured by the 3 sub-meters (lights, electronics, heating...)
hourly["other_kwh"] = (hourly["global_kwh"]
                       - hourly[["sub1_kwh", "sub2_kwh", "sub3_kwh"]].sum(axis=1)).clip(lower=0)
hourly.describe().round(3)

# %% [markdown]
# ### 2.4 Exploration

# %%
fig, axes = plt.subplots(2, 2, figsize=(15, 8))

daily_total = hourly["global_kwh"].resample("D").sum(min_count=24)
daily_total.plot(ax=axes[0, 0], lw=0.6)
daily_total.rolling(30).mean().plot(ax=axes[0, 0], color="red", label="30-day mean")
axes[0, 0].set_title("Daily consumption (kWh): strong yearly seasonality")
axes[0, 0].set_ylabel("kWh / day")
axes[0, 0].legend()

profile = hourly.assign(hour=hourly.index.hour,
                        weekend=np.where(hourly.index.day_of_week >= 5, "weekend", "weekday"))
sns.lineplot(data=profile, x="hour", y="global_kwh", hue="weekend", ax=axes[0, 1], errorbar=None)
axes[0, 1].set_title("Average daily profile: morning and evening peaks")
axes[0, 1].set_ylabel("kWh in the hour")

monthly = hourly["global_kwh"].groupby(hourly.index.month).mean()
monthly.plot(kind="bar", ax=axes[1, 0], color="tab:orange")
axes[1, 0].set_title("Mean hourly consumption by month: winter is higher")
axes[1, 0].set_xlabel("month")

shares = hourly[["sub1_kwh", "sub2_kwh", "sub3_kwh", "other_kwh"]].sum()
axes[1, 1].pie(shares, labels=["Kitchen", "Laundry", "Water heater + AC", "Other"],
               autopct="%1.0f%%", startangle=90)
axes[1, 1].set_title("Share of total energy")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What we learn:**
# - Clear **yearly** seasonality (more in winter: heating, lights) and a dip every August (holidays).
# - Clear **daily** pattern: low at night, a morning peak, and a big evening peak (19h–22h).
#   Weekends have more consumption in the middle of the day (people at home).
# - The water heater + AC is the largest sub-meter; more than half of the energy is "other".
#
# This tells us which features will help: the hour of day, day of week, month, and recent consumption.

# %% [markdown]
# ## 3. Feature engineering and time-based split
#
# ### 3.1 Forecasting set-up
# We do a **day-ahead forecast**. At midnight before day *D*, we predict the 24 hourly values of day *D*
# (a **multi-step** forecast). We use only information known at that moment:
# - **lag features**: yesterday's 24 hourly values, and the 24 values of the same weekday last week
# - **rolling-window features**: mean, standard deviation and max over the last 7 days
# - **calendar features** for day D: day of week, weekend, French public holiday, month (as sin/cos)
#
# This uses the **direct multi-output strategy**: one sample per day, 24 targets.
# (The alternative, a recursive strategy, predicts 1 hour and feeds the prediction back 24 times;
# its errors add up along the horizon.)
#
# The feature code is written to `hf_space/features.py`, so **the Gradio app uses exactly the same
# code** as the notebook.

# %%
# %%writefile hf_space/features.py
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

# %%
import importlib
import features
importlib.reload(features)  # pick up the file we just wrote
from features import (day_matrices, make_daily_features, make_hourly_features, DayTypeClusterer,
                      LAG_COLS, TARGET_COLS, DAILY_FEATURES, DAILY_NUMERIC,
                      HOURLY_FEATURES, HOURLY_NUMERIC, SUB_COLS)

mats = day_matrices(hourly)

# One row per day: features (known at midnight) + the 24 targets of that day
daily_rows = []
for day in mats["global_kwh"].index:
    feats = make_daily_features(mats, day)
    target = mats["global_kwh"].loc[day]
    if feats is None or target.isna().any():
        continue  # skip days with a long gap in the past week or in the day itself
    feats.update({f"y_{h:02d}": target[h] for h in range(24)})
    feats["date"] = day
    daily_rows.append(feats)
daily = pd.DataFrame(daily_rows).set_index("date")

# One row per hour (24 per day) for the hourly tasks (classification and sub-meters)
hourly_parts = []
for day in daily.index:
    part = make_hourly_features(mats, day)
    part["global_kwh"] = mats["global_kwh"].loc[day].to_numpy()
    for k in (1, 2, 3):
        part[f"sub{k}_kwh"] = mats[f"sub{k}_kwh"].loc[day].to_numpy()
    hourly_parts.append(part)
hourly_ds = pd.concat(hourly_parts)
hourly_ds = hourly_ds.dropna()  # a few hours where a sub-meter lag is missing

print("Daily dataset:", daily.shape, "| Hourly dataset:", hourly_ds.shape)
daily[DAILY_FEATURES[:3] + ["roll7_mean", "dayofweek", "is_holiday", "y_00", "y_19"]].head()

# %% [markdown]
# ### 3.2 Time-based split (no shuffling!)
# With time series, a random split would let the model "see the future". We split by date:
# - **train**: Dec 2006 to Dec 2009 (3 years, all seasons)
# - **test**: Jan to Nov 2010, never used until the final evaluation
#
# Inside the training set, hyperparameters are tuned with **`TimeSeriesSplit`** (5 folds): each fold
# trains on the past and validates on the period right after it.

# %%
from sklearn.model_selection import TimeSeriesSplit

TEST_START = "2010-01-01"
train_d, test_d = daily.loc[:"2009-12-31"], daily.loc[TEST_START:]
X_train_d, Y_train_d = train_d[DAILY_FEATURES], train_d[TARGET_COLS]
X_test_d, Y_test_d = test_d[DAILY_FEATURES], test_d[TARGET_COLS]

train_h, test_h = hourly_ds.loc[:"2009-12-31"], hourly_ds.loc[TEST_START:]

assert train_d.index.max() < test_d.index.min()
print(f"Daily  train: {len(train_d)} days ({train_d.index.min().date()} -> {train_d.index.max().date()})")
print(f"Daily  test : {len(test_d)} days ({test_d.index.min().date()} -> {test_d.index.max().date()})")
print(f"Hourly train: {len(train_h)} rows | test: {len(test_h)} rows")

tscv = TimeSeriesSplit(n_splits=5)

# Visualise the 5 folds
fig, ax = plt.subplots(figsize=(12, 2.5))
for i, (tr, va) in enumerate(tscv.split(X_train_d)):
    ax.plot(train_d.index[tr], [i] * len(tr), color="tab:blue", lw=6)
    ax.plot(train_d.index[va], [i] * len(va), color="tab:orange", lw=6)
ax.plot(test_d.index, [5.2] * len(test_d), color="tab:red", lw=6)
ax.set_yticks(range(6))
ax.set_yticklabels([f"fold {i + 1}" for i in range(5)] + ["test"])
ax.set_title("TimeSeriesSplit: train (blue) always before validation (orange); test (red) at the end")
plt.show()

# %% [markdown]
# ## 4. Unsupervised learning: day types and abnormal days
#
# Each day is a **load curve**: a vector of 24 hourly values (kWh). We study the training days only,
# so the test period stays unseen.
#
# ### 4.1 Dimensionality reduction: PCA and t-SNE

# %%
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

curves = train_d[TARGET_COLS].to_numpy()           # (days, 24) load curves in kWh
curve_info = pd.DataFrame(index=train_d.index)
curve_info["weekend"] = np.where(train_d.index.day_of_week >= 5, "weekend", "weekday")
curve_info["season"] = train_d.index.month.map(
    {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
     6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"})
curve_info["total_kwh"] = curves.sum(axis=1)

pca = PCA(random_state=SEED).fit(curves)
print("Variance explained by the first 5 components:", pca.explained_variance_ratio_[:5].round(3))
print("Cumulative (5 components):", pca.explained_variance_ratio_[:5].sum().round(3))
pcs = pca.transform(curves)[:, :2]
tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca").fit_transform(
    StandardScaler().fit_transform(curves))

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
sns.scatterplot(x=pcs[:, 0], y=pcs[:, 1], hue=curve_info["season"], s=12, ax=axes[0])
axes[0].set_title("PCA of daily curves, coloured by season")
axes[0].set_xlabel("PC1")
axes[0].set_ylabel("PC2")
sns.scatterplot(x=tsne[:, 0], y=tsne[:, 1], hue=curve_info["season"], s=12, ax=axes[1])
axes[1].set_title("t-SNE, coloured by season")
sns.scatterplot(x=tsne[:, 0], y=tsne[:, 1], hue=curve_info["weekend"], s=12, ax=axes[2])
axes[2].set_title("t-SNE, coloured by weekday / weekend")
plt.tight_layout()
plt.show()

# What do the first two components mean? Plot them as curves over the 24 hours.
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(range(24), pca.components_[0], label="PC1")
ax.plot(range(24), pca.components_[1], label="PC2")
ax.axhline(0, color="grey", lw=0.5)
ax.set_xlabel("hour")
ax.set_title("PCA components as daily patterns")
ax.legend()
plt.show()

# %% [markdown]
# _Interpretation written after looking at the plots: see the markdown cell after the clustering._
#
# ### 4.2 Clustering the daily curves: K-means
# We choose the number of clusters *k* with the elbow (inertia) and the silhouette score.

# %%
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score

ks = range(2, 9)
inertias, silhouettes = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(curves)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(curves, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].plot(list(ks), inertias, "o-")
axes[0].set_title("Elbow: inertia vs k")
axes[1].plot(list(ks), silhouettes, "o-", color="tab:green")
axes[1].set_title("Silhouette score vs k")
for a in axes:
    a.set_xlabel("k")
plt.tight_layout()
plt.show()
print(pd.DataFrame({"k": list(ks), "inertia": np.round(inertias), "silhouette": np.round(silhouettes, 3)}))

# %%
N_DAY_TYPES = 4  # chosen from the elbow / silhouette plots above (and easy to interpret)
kmeans = KMeans(n_clusters=N_DAY_TYPES, n_init=10, random_state=SEED).fit(curves)
curve_info["kmeans"] = kmeans.labels_

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for c in range(N_DAY_TYPES):
    axes[0].plot(range(24), kmeans.cluster_centers_[c], lw=2,
                 label=f"cluster {c} ({(kmeans.labels_ == c).sum()} days)")
axes[0].set_xlabel("hour")
axes[0].set_ylabel("kWh")
axes[0].set_title("K-means: average load curve of each day type")
axes[0].legend()
sns.scatterplot(x=pcs[:, 0], y=pcs[:, 1], hue=curve_info["kmeans"], palette="tab10", s=12, ax=axes[1])
axes[1].set_title("K-means clusters in the PCA plane")
plt.tight_layout()
plt.show()

summary = curve_info.groupby("kmeans").agg(days=("total_kwh", "size"),
                                           mean_total_kwh=("total_kwh", "mean"),
                                           weekend_share=("weekend", lambda s: (s == "weekend").mean()))
season_share = pd.crosstab(curve_info["kmeans"], curve_info["season"], normalize="index")
display(pd.concat([summary, season_share], axis=1).round(2))

# %% [markdown]
# ### 4.3 Hierarchical clustering (Ward)

# %%
from scipy.cluster.hierarchy import linkage, dendrogram

Z = linkage(curves, method="ward")
fig, ax = plt.subplots(figsize=(12, 3.5))
dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, no_labels=True)
ax.set_title("Ward dendrogram of the daily curves (last 30 merges)")
plt.show()

hier = AgglomerativeClustering(n_clusters=N_DAY_TYPES, linkage="ward").fit(curves)
curve_info["hierarchical"] = hier.labels_
print("Agreement between K-means and hierarchical (adjusted Rand index):",
      round(adjusted_rand_score(curve_info["kmeans"], curve_info["hierarchical"]), 3))
display(pd.crosstab(curve_info["kmeans"], curve_info["hierarchical"],
                    rownames=["k-means"], colnames=["hierarchical"]))

# %% [markdown]
# **Interpretation of PCA, t-SNE and the clusters** (cluster numbers can change between library versions,
# so the groups are described by their curves; the numbers below come from our run):
#
# - **PCA:** 5 components keep about 70% of the variance of the 24 hours.
#   - **PC1 (36%)** is positive at every hour, highest in the evening: it measures *how much* energy the day uses.
#     Winter days lie on the right, summer days on the left.
#   - **PC2 (13%)** is positive in the morning and evening and negative at midday: it separates days when the
#     house is *empty at midday* (people at work) from days when *someone is at home*.
# - **t-SNE** shows the same thing more clearly: summer days form their own region (with a dense blob of
#   near-empty-house days, the holidays), and most weekend days gather on one side.
# - **K-means (k = 4).** The silhouette is highest for k = 2, but it is low for every k (0.11–0.23):
#   daily curves form a continuum rather than well-separated groups. We keep k = 4 because these 4 groups
#   are easy to interpret and useful:
#
# | Day type | Days | kWh/day | Weekend share | Typical curve |
# |---|---|---|---|---|
# | **Workday** | ~394 | ~26 | 8% | morning peak at 7h, low at midday (nobody home), evening peak at 20–21h |
# | **At home during the day** | ~233 | ~32 | 42% | high plateau from 11h to 16h (cooking, laundry) |
# | **Big winter / weekend day** | ~150 | ~42 | 67% (53% winter) | high all day, very large evening peak (≈3.5 kWh at 19–20h) |
# | **Low day (summer, away)** | ~299 | ~15 | 25% (60% summer) | flat and low all day: summer, or the house is nearly empty |
#
# - **Hierarchical clustering (Ward)** finds the *low day* group almost identically, but splits the
#   other days differently (adjusted Rand index 0.39). This confirms the groups have soft boundaries.

# %% [markdown]
# ### 4.4 Abnormal days: Isolation Forest and DBSCAN
# - **Isolation Forest** isolates points with random splits; abnormal days are isolated quickly.
# - **DBSCAN** groups dense regions; points in no dense region are labelled noise (`-1`) = abnormal.
#   We run it on the standardised first 5 PCA components and pick `eps` from the k-distance plot.

# %%
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors

iso = IsolationForest(contamination=0.03, random_state=SEED).fit(curves)
curve_info["iso_abnormal"] = iso.predict(curves) == -1

pcs5 = StandardScaler().fit_transform(PCA(n_components=5, random_state=SEED).fit_transform(curves))
MIN_SAMPLES = 10
dist = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(pcs5).kneighbors(pcs5)[0][:, -1]
EPS = float(np.quantile(dist, 0.97))  # the "knee": 97% of days have a closer 10th neighbour
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(np.sort(dist))
ax.axhline(EPS, color="red", ls="--", label=f"eps = {EPS:.2f}")
ax.set_title("k-distance plot (10th nearest neighbour)")
ax.legend()
plt.show()

db = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit(pcs5)
curve_info["dbscan_abnormal"] = db.labels_ == -1
print("Abnormal days: Isolation Forest =", curve_info["iso_abnormal"].sum(),
      "| DBSCAN =", curve_info["dbscan_abnormal"].sum(),
      "| both =", (curve_info["iso_abnormal"] & curve_info["dbscan_abnormal"]).sum())

normal_mean = curves[~curve_info["iso_abnormal"]].mean(axis=0)
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].scatter(train_d.index, curve_info["total_kwh"], s=5, c="lightgrey", label="normal")
ab = curve_info[curve_info["iso_abnormal"] | curve_info["dbscan_abnormal"]]
axes[0].scatter(ab.index, ab["total_kwh"], s=12, c="red", label="abnormal (either method)")
axes[0].set_title("Daily total: abnormal days")
axes[0].legend()
axes[1].plot(range(24), normal_mean, "k", lw=3, label="mean of normal days")
for d in ab.sort_values("total_kwh").index[[0, 1, -2, -1]]:
    axes[1].plot(range(24), train_d.loc[d, TARGET_COLS].to_numpy(), label=str(d.date()))
axes[1].set_title("Examples of abnormal days")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

flagged = curve_info[curve_info["iso_abnormal"] | curve_info["dbscan_abnormal"]].sort_values("total_kwh")
flagged = flagged.assign(dayname=flagged.index.day_name())[
    ["dayname", "season", "total_kwh", "iso_abnormal", "dbscan_abnormal"]].round(1)
print(f"Normal days: mean {curve_info['total_kwh'].mean():.1f} kWh/day. "
      "Flagged days with the lowest and the highest consumption:")
display(pd.concat([flagged.head(6), flagged.tail(8)]))

# %% [markdown]
# **Interpretation of the abnormal days.**
# - **Isolation Forest flags 33 days** (we asked for 3%). **DBSCAN flags 8**, and 7 of those 8 are also
#   flagged by Isolation Forest.
# - Almost all are **winter days with very high consumption** (45–67 kWh, against about 25 kWh on average).
#   Examples: 26 Dec 2006 and 1 Jan 2007, holidays at home with heating and cooking.
# - Some others have an **unusual shape**: high consumption during the night (0h–5h) and then a low day.
# - The very low days (≈5 kWh, house empty in August) are *not* flagged. Their flat curve is common
#   (it is a whole cluster), so it is not an outlier in shape.
# - **Why it matters:** these days are hard to forecast. They explain part of the largest errors in section 5.
#
# ### 4.5 The day type as a forecast feature
# The custom transformer `DayTypeClusterer` (in `features.py`) runs K-means on **yesterday's**
# 24-hour curve and adds its cluster as one-hot columns. It is a step of the Pipeline, so in each
# cross-validation fold K-means is fitted on the training rows only. In section 5 we check whether it helps.

# %% [markdown]
# ## 5. Task A: 24-hour forecast
#
# ### 5.1 Pre-processing pipeline
# All pre-processing lives in a `ColumnTransformer` inside each model's `Pipeline`, so scaling and
# clustering are learned on the training folds only (**no data leakage**):
# - numeric features → `StandardScaler` (needed by linear models, KNN and SVM)
# - day of week → `OneHotEncoder`
# - yesterday's curve → `DayTypeClusterer` (K-means day type, one-hot)

# %%
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform


def make_daily_preprocessor(use_day_type=True):
    steps = [("num", StandardScaler(), DAILY_NUMERIC),
             ("dow", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["dayofweek"])]
    if use_day_type:
        steps.append(("daytype", DayTypeClusterer(n_clusters=N_DAY_TYPES, random_state=SEED), LAG_COLS))
    return ColumnTransformer(steps)


class YesterdayRegressor(BaseEstimator, RegressorMixin):
    """Seasonal-naive baseline: tomorrow will look exactly like yesterday."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return X[LAG_COLS].to_numpy()


def mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

# %% [markdown]
# ### 5.2 Models and hyperparameter search
# - **Baselines:** "same as yesterday" (seasonal naive) and the mean training profile (`DummyRegressor`)
# - **Course models:** Ridge (linear), KNN, SVM (SVR), decision tree, random forest
# - **Gradient boosting:** XGBoost and LightGBM
#
# Each model is tuned with `RandomizedSearchCV` on the training set with `TimeSeriesSplit(5)`.
# The score is the **MAE** (mean absolute error in kWh per hour), averaged over the 24 horizons.
# SVR and LightGBM predict one output each, so they are wrapped in `MultiOutputRegressor`
# (24 models, one per hour of the day).

# %%
forecast_models = {
    "Ridge": (Ridge(),
              {"model__alpha": loguniform(1e-2, 1e3)}),
    "KNN": (KNeighborsRegressor(),
            {"model__n_neighbors": randint(3, 60), "model__weights": ["uniform", "distance"]}),
    "SVR": (MultiOutputRegressor(SVR()),
            {"model__estimator__C": loguniform(1e-2, 1e2), "model__estimator__epsilon": loguniform(1e-3, 0.3),
             "model__estimator__gamma": ["scale", 0.003, 0.01]}),
    "DecisionTree": (DecisionTreeRegressor(random_state=SEED),
                     {"model__max_depth": randint(2, 15), "model__min_samples_leaf": randint(5, 60)}),
    "RandomForest": (RandomForestRegressor(random_state=SEED, n_jobs=1),
                     {"model__n_estimators": [200], "model__max_depth": [6, 10, 16, None],
                      "model__min_samples_leaf": randint(2, 20), "model__max_features": [0.3, 0.5, 1.0]}),
    "XGBoost": (XGBRegressor(random_state=SEED, n_jobs=1, tree_method="hist"),
                {"model__n_estimators": randint(100, 250), "model__max_depth": randint(2, 5),
                 "model__learning_rate": loguniform(0.02, 0.2), "model__subsample": uniform(0.6, 0.4),
                 "model__colsample_bytree": uniform(0.4, 0.6)}),
    "LightGBM": (MultiOutputRegressor(LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=1)),
                 {"model__estimator__n_estimators": randint(100, 300),
                  "model__estimator__num_leaves": randint(4, 32),
                  "model__estimator__learning_rate": loguniform(0.01, 0.2),
                  "model__estimator__min_child_samples": randint(10, 60),
                  "model__estimator__colsample_bytree": uniform(0.4, 0.6)}),
}
# Fewer iterations for the slow ensembles, so the notebook stays fast on a CPU (Colab: 2 cores)
N_ITER = {"Ridge": 15, "KNN": 15, "SVR": 12, "DecisionTree": 15, "RandomForest": 6, "XGBoost": 6,
          "LightGBM": 6}

results_a = []      # one row per model: params, CV score, test score
fitted_a = {}       # the refitted best pipeline of each model


def record(task, name, pipe, cv_score, params, X_te, y_te, score_fn, score_name, fit_seconds):
    """Evaluate a fitted pipeline on the test set and append a row to the results table."""
    test_score = score_fn(y_te, pipe.predict(X_te))
    row = {"task": task, "model": name, "params": params, f"cv_{score_name}": cv_score,
           f"test_{score_name}": test_score, "fit_seconds": round(fit_seconds, 1)}
    print(f"{name:<22} CV {score_name} = {cv_score:.4f} | test {score_name} = {test_score:.4f} "
          f"| {fit_seconds:.0f}s")
    return row


# Baselines (nothing to tune: CV score from plain cross-validation)
for name, est in [("Baseline: yesterday", YesterdayRegressor()),
                  ("Baseline: mean profile", DummyRegressor(strategy="mean"))]:
    t0 = time.time()
    cv = -cross_val_score(est, X_train_d, Y_train_d, cv=tscv, scoring="neg_mean_absolute_error").mean()
    est.fit(X_train_d, Y_train_d)
    fitted_a[name] = est
    results_a.append(record("A: 24h forecast", name, est, cv, "-", X_test_d, Y_test_d, mae, "MAE",
                            time.time() - t0))

for name, (model, space) in forecast_models.items():
    t0 = time.time()
    pipe = Pipeline([("prep", make_daily_preprocessor()), ("model", model)])
    search = RandomizedSearchCV(pipe, space, n_iter=N_ITER[name], cv=tscv, random_state=SEED,
                                scoring="neg_mean_absolute_error", n_jobs=-1)
    search.fit(X_train_d, Y_train_d)
    fitted_a[name] = search.best_estimator_
    params = {k.replace("model__estimator__", "").replace("model__", ""): (round(float(v), 4) if isinstance(v, float) else v)
              for k, v in search.best_params_.items()}
    results_a.append(record("A: 24h forecast", name, search.best_estimator_, -search.best_score_, params,
                            X_test_d, Y_test_d, mae, "MAE", time.time() - t0))

# %% [markdown]
# ### 5.3 Results table (Task A)

# %%
table_a = pd.DataFrame(results_a)
table_a["test_RMSE"] = [rmse(Y_test_d, fitted_a[m].predict(X_test_d)) for m in table_a["model"]]
table_a = table_a.sort_values("cv_MAE").reset_index(drop=True)
display(table_a.style.format({"cv_MAE": "{:.4f}", "test_MAE": "{:.4f}", "test_RMSE": "{:.4f}"})
        .background_gradient(subset=["cv_MAE", "test_MAE"], cmap="RdYlGn_r"))

# The best model is chosen on the CV score (the test set is only used to report the final score)
tuned = table_a[~table_a["model"].str.startswith("Baseline")]
BEST_FORECASTER = tuned.iloc[0]["model"]
best_forecaster = fitted_a[BEST_FORECASTER]
naive_mae = table_a.set_index("model").loc["Baseline: yesterday", "test_MAE"]
best_mae = table_a.set_index("model").loc[BEST_FORECASTER, "test_MAE"]
print(f"Best model (by CV): {BEST_FORECASTER} | test MAE {best_mae:.4f} vs naive {naive_mae:.4f} "
      f"-> {100 * (1 - best_mae / naive_mae):.1f}% better than 'same as yesterday'")

# %% [markdown]
# ### 5.4 Does the day-type cluster feature help? (ablation)
# Same best model, same hyperparameters, with and without the `DayTypeClusterer` step.

# %%
ablation = []
for use_dt in [True, False]:
    pipe = clone(best_forecaster)
    pipe.steps[0] = ("prep", make_daily_preprocessor(use_day_type=use_dt))
    cv = -cross_val_score(pipe, X_train_d, Y_train_d, cv=tscv, scoring="neg_mean_absolute_error",
                          n_jobs=-1).mean()
    pipe.fit(X_train_d, Y_train_d)
    ablation.append({"day-type feature": use_dt, "cv_MAE": cv, "test_MAE": mae(Y_test_d, pipe.predict(X_test_d))})
display(pd.DataFrame(ablation).round(4))

# %% [markdown]
# ### 5.5 Error by horizon and example forecasts

# %%
pred_test = pd.DataFrame(best_forecaster.predict(X_test_d), index=X_test_d.index, columns=TARGET_COLS)
naive_test = X_test_d[LAG_COLS].set_axis(TARGET_COLS, axis=1)
fig, axes = plt.subplots(1, 2, figsize=(15, 4))
axes[0].plot(range(24), np.abs(pred_test - Y_test_d).mean().values, "o-", label=BEST_FORECASTER)
axes[0].plot(range(24), np.abs(naive_test - Y_test_d).mean().values, "o-", label="same as yesterday")
axes[0].set_xlabel("hour of the forecast day")
axes[0].set_ylabel("test MAE (kWh)")
axes[0].set_title("Test error by hour")
axes[0].legend()
week = slice("2010-02-01", "2010-02-07")
week_days = pred_test.loc[week].index  # test days of that week (a skipped day stays out)
week_hours = (week_days.values[:, None] + pd.to_timedelta(range(24), unit="h").values).ravel()
axes[1].plot(week_hours, Y_test_d.loc[week_days].to_numpy().ravel(), label="actual", color="black", lw=1)
axes[1].plot(week_hours, pred_test.loc[week_days].to_numpy().ravel(), label=BEST_FORECASTER, color="tab:blue")
axes[1].set_title("One test week: actual vs day-ahead forecast")
axes[1].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Prediction intervals with quantile regression (LightGBM)
# A point forecast is not enough to plan production: we also want an **uncertainty band**.
# LightGBM with `objective="quantile"` learns a chosen quantile instead of the mean. We train 3 models:
# - α = 0.05 (lower bound), α = 0.5 (median), α = 0.95 (upper bound) → a **90% prediction interval**.
#
# The tree hyperparameters were already tuned with `TimeSeriesSplit` for the LightGBM forecaster in 5.2,
# so we reuse them and only change the loss (tuning each quantile again costs a lot of CPU for little gain).
# We check the quantile models with the **pinball loss** (the right loss for a quantile).
# A good interval contains the true value about 90% of the time (**coverage**) while staying narrow.

# %%
from sklearn.metrics import mean_pinball_loss

QUANTILES = [0.05, 0.5, 0.95]
lgbm_best_params = fitted_a["LightGBM"].named_steps["model"].estimator.get_params()
quantile_models = {}
t0 = time.time()
for q in QUANTILES:
    est = LGBMRegressor(**{**lgbm_best_params, "objective": "quantile", "alpha": q})
    pipe = Pipeline([("prep", make_daily_preprocessor()), ("model", MultiOutputRegressor(est, n_jobs=-1))])
    quantile_models[q] = pipe.fit(X_train_d, Y_train_d)
    quantile_models[q].named_steps["model"].n_jobs = 1  # predict in one process (faster in the app)
print(f"3 quantile models x 24 hours trained in {time.time() - t0:.0f}s")


def predict_quantiles(X):
    """Return (lower, median, upper) arrays; sorted so the bounds never cross."""
    preds = np.stack([quantile_models[q].predict(X) for q in QUANTILES])  # (3, n_days, 24)
    preds = np.sort(preds, axis=0)
    return preds[0], preds[1], preds[2]


lo, med, hi = predict_quantiles(X_test_d)
Y = Y_test_d.to_numpy()
coverage = ((Y >= lo) & (Y <= hi)).mean()
width = (hi - lo).mean()
print(f"\nTest coverage of the 90% interval: {100 * coverage:.1f}%  |  mean width: {width:.3f} kWh")
print(f"Test MAE of the median model: {mae(Y, med):.4f}")
for q, p in zip(QUANTILES, [lo, med, hi]):
    print(f"Pinball loss (test) q={q}: {mean_pinball_loss(Y, p, alpha=q):.4f}")

fig, axes = plt.subplots(1, 3, figsize=(17, 4), sharey=True)
for ax, d in zip(axes, ["2010-02-10", "2010-05-16", "2010-10-20"]):
    i = X_test_d.index.get_loc(pd.Timestamp(d))
    ax.fill_between(range(24), lo[i], hi[i], alpha=0.3, label="90% interval")
    ax.plot(range(24), med[i], label="median forecast")
    ax.plot(range(24), Y[i], "k.--", label="actual")
    ax.set_title(f"{d} ({pd.Timestamp(d).day_name()})")
    ax.set_xlabel("hour")
axes[0].set_ylabel("kWh")
axes[0].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Task B: classification of each hour's consumption level
# Each hour is labelled **Low / Medium / High / Peak** using the quartiles of the **training** hourly
# consumption (computed on the training set only, to avoid leakage). The 4 classes are therefore balanced
# in the training set. Features are the hourly day-ahead features (same hour yesterday, same hour last week,
# hour, calendar...). Metric: **macro F1** (average F1 over the 4 classes).

# %%
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, ConfusionMatrixDisplay, classification_report
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

LEVELS = ["Low", "Medium", "High", "Peak"]
level_thresholds = train_h["global_kwh"].quantile([0.25, 0.5, 0.75]).to_numpy()
print("Thresholds (kWh in the hour):", level_thresholds.round(3))


def to_level(kwh):
    """0 = Low, 1 = Medium, 2 = High, 3 = Peak."""
    return np.digitize(kwh, level_thresholds)


X_train_h, X_test_h = train_h[HOURLY_FEATURES], test_h[HOURLY_FEATURES]
yc_train, yc_test = to_level(train_h["global_kwh"]), to_level(test_h["global_kwh"])
print("Test class shares:", np.bincount(yc_test) / len(yc_test))


def make_hourly_preprocessor():
    return ColumnTransformer([("num", StandardScaler(), HOURLY_NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["hour", "dayofweek"])])


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")


classifiers = {
    "LogisticRegression": (LogisticRegression(max_iter=2000),
                           {"model__C": loguniform(1e-3, 1e2)}),
    "KNN": (KNeighborsClassifier(),
            {"model__n_neighbors": randint(5, 100), "model__weights": ["uniform", "distance"]}),
    "SVM (SVC)": (SVC(),
                  {"model__C": loguniform(1e-1, 1e1), "model__gamma": ["scale", 0.01]}),
    "DecisionTree": (DecisionTreeClassifier(random_state=SEED),
                     {"model__max_depth": randint(3, 15), "model__min_samples_leaf": randint(10, 200)}),
    "RandomForest": (RandomForestClassifier(random_state=SEED, n_jobs=1),
                     {"model__n_estimators": [200], "model__max_depth": [8, 12, 16],
                      "model__min_samples_leaf": randint(5, 50), "model__max_features": ["sqrt", 0.5]}),
    "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist"),
                {"model__n_estimators": randint(100, 400), "model__max_depth": randint(3, 8),
                 "model__learning_rate": loguniform(0.02, 0.2), "model__subsample": uniform(0.6, 0.4)}),
    "LightGBM": (LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=1),
                 {"model__n_estimators": randint(100, 400), "model__num_leaves": randint(8, 64),
                  "model__learning_rate": loguniform(0.02, 0.2), "model__min_child_samples": randint(10, 100)}),
}
# The RBF SVC is slow on 26,000 rows (its cost grows about with the square of the number of rows), so it is
# trained on the most recent 12 months of the training set only. The test set is the same for every model.
TRAIN_ROWS_B = {"SVM (SVC)": 24 * 365}
N_ITER_B = {"LogisticRegression": 8, "KNN": 6, "SVM (SVC)": 3, "DecisionTree": 10, "RandomForest": 5,
            "XGBoost": 6, "LightGBM": 6}

results_b, fitted_b = [], {}
t0 = time.time()
dummy = DummyClassifier(strategy="stratified", random_state=SEED)
cv = cross_val_score(dummy, X_train_h, yc_train, cv=tscv, scoring="f1_macro").mean()
fitted_b["Baseline: random (stratified)"] = dummy.fit(X_train_h, yc_train)
results_b.append(record("B: hourly level", "Baseline: random (stratified)", dummy, cv, "-",
                        X_test_h, yc_test, macro_f1, "macroF1", time.time() - t0))

for name, (model, space) in classifiers.items():
    t0 = time.time()
    n_rows = TRAIN_ROWS_B.get(name, len(X_train_h))  # all rows, except for the SVC
    pipe = Pipeline([("prep", make_hourly_preprocessor()), ("model", model)])
    search = RandomizedSearchCV(pipe, space, n_iter=N_ITER_B[name], cv=tscv, random_state=SEED,
                                scoring="f1_macro", n_jobs=-1)
    search.fit(X_train_h.iloc[-n_rows:], yc_train[-n_rows:])
    fitted_b[name] = search.best_estimator_
    params = {k.replace("model__", ""): (round(float(v), 4) if isinstance(v, float) else v)
              for k, v in search.best_params_.items()}
    results_b.append(record("B: hourly level", name, search.best_estimator_, search.best_score_, params,
                            X_test_h, yc_test, macro_f1, "macroF1", time.time() - t0))

# An alternative without a classifier: take the 24h regression forecast (Task A) and apply the thresholds
reg_levels = to_level(pd.DataFrame(best_forecaster.predict(test_d[DAILY_FEATURES]), index=test_d.index)
                      .stack().to_numpy())
y_levels_daily_order = to_level(test_d[TARGET_COLS].stack().to_numpy())
results_b.append({"task": "B: hourly level", "model": f"Task A forecast ({BEST_FORECASTER}) + thresholds",
                  "params": "-", "cv_macroF1": np.nan,
                  "test_macroF1": macro_f1(y_levels_daily_order, reg_levels), "fit_seconds": 0})
print(f"Regression + thresholds: test macro F1 = {results_b[-1]['test_macroF1']:.4f}")

# %%
table_b = pd.DataFrame(results_b).sort_values("cv_macroF1", ascending=False, na_position="last").reset_index(drop=True)
display(table_b.style.format({"cv_macroF1": "{:.4f}", "test_macroF1": "{:.4f}"})
        .background_gradient(subset=["cv_macroF1", "test_macroF1"], cmap="RdYlGn"))

tuned_b = table_b[~table_b["model"].str.startswith(("Baseline", "Task A"))]
BEST_CLASSIFIER = tuned_b.iloc[0]["model"]
best_classifier = fitted_b[BEST_CLASSIFIER]
yc_pred = best_classifier.predict(X_test_h)
print(f"Best classifier (by CV): {BEST_CLASSIFIER} | test accuracy {accuracy_score(yc_test, yc_pred):.3f}")
print(classification_report(yc_test, yc_pred, target_names=LEVELS))
ConfusionMatrixDisplay.from_predictions(yc_test, yc_pred, display_labels=LEVELS, normalize="true",
                                        values_format=".2f", cmap="Blues")
plt.title(f"Confusion matrix (test, row-normalised): {BEST_CLASSIFIER}")
plt.grid(False)
plt.show()

# %% [markdown]
# ## 8. Task C: multi-output regression of the 3 sub-meters
# For every hour we predict 3 values at once: kitchen (sub 1), laundry (sub 2) and water heater + AC (sub 3),
# in kWh. Ridge, KNN, decision tree, random forest and XGBoost handle several outputs natively; LightGBM is
# wrapped in `MultiOutputRegressor`. (The SVR is left out here: one RBF SVR per output on 26,000 rows is slow
# on a CPU, and it was already compared in Task A.) Metric: MAE averaged over the 3 outputs.

# %%
Ys_train, Ys_test = train_h[SUB_COLS], test_h[SUB_COLS]

sub_models = {
    "Ridge": (Ridge(), {"model__alpha": loguniform(1e-2, 1e3)}),
    "KNN": (KNeighborsRegressor(), {"model__n_neighbors": randint(5, 100), "model__weights": ["uniform", "distance"]}),
    "DecisionTree": (DecisionTreeRegressor(random_state=SEED),
                     {"model__max_depth": randint(3, 15), "model__min_samples_leaf": randint(10, 200)}),
    "RandomForest": (RandomForestRegressor(random_state=SEED, n_jobs=1),
                     {"model__n_estimators": [200], "model__max_depth": [8, 12, 16],
                      "model__min_samples_leaf": randint(5, 50), "model__max_features": [0.3, 0.6]}),
    "XGBoost": (XGBRegressor(random_state=SEED, n_jobs=1, tree_method="hist"),
                {"model__n_estimators": randint(100, 400), "model__max_depth": randint(3, 8),
                 "model__learning_rate": loguniform(0.02, 0.2), "model__subsample": uniform(0.6, 0.4)}),
    "LightGBM": (MultiOutputRegressor(LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=1)),
                 {"model__estimator__n_estimators": randint(100, 400),
                  "model__estimator__num_leaves": randint(8, 64),
                  "model__estimator__learning_rate": loguniform(0.02, 0.2)}),
}
N_ITER_C = {"Ridge": 8, "KNN": 6, "DecisionTree": 10, "RandomForest": 4, "XGBoost": 6, "LightGBM": 6}

results_c, fitted_c = [], {}
t0 = time.time()
dummy = DummyRegressor(strategy="mean")
cv = -cross_val_score(dummy, X_train_h, Ys_train, cv=tscv, scoring="neg_mean_absolute_error").mean()
fitted_c["Baseline: training mean"] = dummy.fit(X_train_h, Ys_train)
results_c.append(record("C: sub-meters", "Baseline: training mean", dummy, cv, "-", X_test_h, Ys_test, mae, "MAE",
                        time.time() - t0))
for name, (model, space) in sub_models.items():
    t0 = time.time()
    pipe = Pipeline([("prep", make_hourly_preprocessor()), ("model", model)])
    search = RandomizedSearchCV(pipe, space, n_iter=N_ITER_C[name], cv=tscv, random_state=SEED,
                                scoring="neg_mean_absolute_error", n_jobs=-1)
    search.fit(X_train_h, Ys_train)
    fitted_c[name] = search.best_estimator_
    params = {k.replace("model__estimator__", "").replace("model__", ""): (round(float(v), 4) if isinstance(v, float) else v)
              for k, v in search.best_params_.items()}
    results_c.append(record("C: sub-meters", name, search.best_estimator_, -search.best_score_, params,
                            X_test_h, Ys_test, mae, "MAE", time.time() - t0))

# %%
table_c = pd.DataFrame(results_c).sort_values("cv_MAE").reset_index(drop=True)
display(table_c.style.format({"cv_MAE": "{:.4f}", "test_MAE": "{:.4f}"})
        .background_gradient(subset=["cv_MAE", "test_MAE"], cmap="RdYlGn_r"))
tuned_c = table_c[~table_c["model"].str.startswith("Baseline")]
BEST_SUBMETER = tuned_c.iloc[0]["model"]
best_submeter = fitted_c[BEST_SUBMETER]
sub_pred = best_submeter.predict(X_test_h)
per_output = pd.DataFrame({
    "MAE best model": [mae(Ys_test.iloc[:, i], sub_pred[:, i]) for i in range(3)],
    "MAE baseline": [mae(Ys_test.iloc[:, i], np.full(len(Ys_test), Ys_train.iloc[:, i].mean())) for i in range(3)],
    "mean actual (kWh)": Ys_test.mean().to_numpy()}, index=["kitchen", "laundry", "water heater + AC"])
print("Best sub-meter model (by CV):", BEST_SUBMETER)
display(per_output.round(4))

# %% [markdown]
# ## 9. Explainability
# ### 9.1 Permutation importance (model-agnostic, on the best forecaster, test set)
# We shuffle one feature at a time and measure how much the test MAE gets worse.

# %%
from sklearn.inspection import permutation_importance

perm = permutation_importance(best_forecaster, X_test_d, Y_test_d, scoring="neg_mean_absolute_error",
                              n_repeats=3, random_state=SEED, n_jobs=-1)
perm_df = (pd.DataFrame({"feature": X_test_d.columns, "MAE increase": perm.importances_mean,
                         "std": perm.importances_std}).sort_values("MAE increase", ascending=False).head(15))
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(perm_df["feature"][::-1], perm_df["MAE increase"][::-1], xerr=perm_df["std"][::-1])
ax.set_title(f"Permutation importance: {BEST_FORECASTER} (test MAE increase)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 9.2 SHAP on the evening peak (19:00–20:00)
# SHAP splits one prediction into a sum of feature contributions, starting from the average prediction.
# We use the tuned LightGBM forecaster (a tree model, so `TreeExplainer` is fast and exact) and explain
# its model for the **19h horizon**, the hour that matters most for production planning.

# %%
import shap

lgbm_pipe = fitted_a["LightGBM"]
prep = lgbm_pipe.named_steps["prep"]
HORIZON = 19
model_19 = lgbm_pipe.named_steps["model"].estimators_[HORIZON]

Xt = prep.transform(X_test_d)
names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
# For readable plots, show numeric features in their original units (not standardised)
n_num = len(DAILY_NUMERIC)
Xt_display = Xt.copy()
Xt_display[:, :n_num] = prep.named_transformers_["num"].inverse_transform(Xt[:, :n_num])

explainer = shap.TreeExplainer(model_19)
raw_sv = explainer(pd.DataFrame(Xt, columns=names))
# Same SHAP values, but the plots show the feature values in their original units
sv = shap.Explanation(values=raw_sv.values, base_values=raw_sv.base_values, data=Xt_display,
                      feature_names=names)

shap.plots.beeswarm(sv, max_display=15, show=False)
plt.title("SHAP values for the 19h forecast (test days)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 9.3 Three individual predictions explained
# A normal weekday, a weekend day, and the test day with the largest error at 19h.

# %%
err_19 = np.abs(model_19.predict(Xt) - Y_test_d[f"y_{HORIZON:02d}"].to_numpy())
weekday_i = X_test_d.index.get_loc(pd.Timestamp("2010-03-10"))
weekend_i = X_test_d.index.get_loc(pd.Timestamp("2010-03-14"))
worst_i = int(np.argmax(err_19))
for title, i in [("Normal weekday", weekday_i), ("Weekend day", weekend_i), ("Largest error", worst_i)]:
    d = X_test_d.index[i]
    print(f"{title}: {d.date()} ({d.day_name()}) | predicted {model_19.predict(Xt[i:i + 1])[0]:.2f} kWh, "
          f"actual {Y_test_d.iloc[i][f'y_{HORIZON:02d}']:.2f} kWh at 19h")
    shap.plots.waterfall(sv[i], max_display=10, show=False)
    plt.title(f"{title}: {d.date()} ({d.day_name()})")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# **What the explanations tell us** (the average 19h prediction, E[f(X)], is about 1.8 kWh):
# - **Global (beeswarm):** the most important features are:
#   - the **season** (`month_cos`: high in winter → higher forecast)
#   - the **last 7 days** (`roll7_mean`, `roll7_std`, `roll7_max`: a busy week predicts a busy evening)
#   - **weekend** (people at home → +0.1 to +0.3 kWh)
#   - the evening values of **yesterday** (`lag_19`–`lag_21`)
#
#   Permutation importance on the SVR gives the same picture: `lag_23`, `is_weekend`, `month_cos` and
#   `roll7_mean` come first, so both models rely on the same signals.
# - **Normal weekday (Wed 10 Mar 2010):** March is still cold (`month_cos` = 0.5 → +0.28 kWh), but it is not
#   a weekend (−0.08) and the last week was calm (−0.08) → 2.1 kWh predicted. The actual value was 1.1 kWh:
#   nobody used much power that evening.
# - **Weekend day (Sun 14 Mar 2010):** every signal points up: winter (+0.35), weekend (+0.19), a busy week
#   (+0.14) and a big day yesterday (40 kWh) → 3.0 kWh predicted (actual 1.65 kWh).
# - **Largest error (Sun 2 May 2010):** May (−0.30) and a calm week (−0.17, −0.11, −0.09) push the forecast
#   down to 1.1 kWh, but the household used 3.8 kWh that evening.
#   Nothing in the past data announced it (a visit, cooking, a machine...). It is the kind of event a
#   day-ahead model cannot see, and the reason we need the uncertainty band.

# %% [markdown]
# ## 10. Global results table
# Every model tried in the three tasks, with its best hyperparameters, its cross-validation score
# (`TimeSeriesSplit`, training set) and its test score (Jan–Nov 2010).

# %%
def unify(table, metric, better):
    t = table.rename(columns={f"cv_{metric}": "cv_score", f"test_{metric}": "test_score"})
    t["metric"] = f"{metric} ({better} is better)"
    return t[["task", "model", "params", "metric", "cv_score", "test_score", "fit_seconds"]]


global_table = pd.concat([unify(table_a, "MAE", "lower"), unify(table_b, "macroF1", "higher"),
                          unify(table_c, "MAE", "lower")], ignore_index=True)
global_table["params"] = global_table["params"].astype(str)
with pd.option_context("display.max_colwidth", 120):
    display(global_table.round(4))
print(f"Quantile LightGBM (90% interval): test coverage {100 * coverage:.1f}%, mean width {width:.3f} kWh")

# %% [markdown]
# ## 11. Saving the models and building the Gradio app
#
# ### 11.1 Save everything needed by the app with `joblib`

# %%
import joblib
import sklearn
import lightgbm
import xgboost
import holidays
import matplotlib

bundle = {
    "forecaster": best_forecaster, "forecaster_name": BEST_FORECASTER,
    "quantile_models": quantile_models,
    "level_classifier": best_classifier, "classifier_name": BEST_CLASSIFIER,
    "level_names": LEVELS, "level_thresholds": level_thresholds,
    "submeter_model": best_submeter, "submeter_name": BEST_SUBMETER,
    "scores": {"forecast_test_mae": float(best_mae), "naive_test_mae": float(naive_mae),
               "interval_coverage": float(coverage), "classifier_test_macro_f1": float(macro_f1(yc_test, yc_pred))},
    "train_end": str(train_d.index.max().date()),
}
joblib.dump(bundle, SPACE_DIR / "model.joblib", compress=3)

# The app needs the past consumption to build the features of any day
hourly[["global_kwh", "sub1_kwh", "sub2_kwh", "sub3_kwh"]].to_csv(SPACE_DIR / "history_hourly.csv",
                                                                   float_format="%.4f")

# requirements.txt pinned to the versions used to train, so the app loads the model safely
(SPACE_DIR / "requirements.txt").write_text("\n".join([
    f"scikit-learn=={sklearn.__version__}", f"lightgbm=={lightgbm.__version__}",
    f"xgboost=={xgboost.__version__}", f"pandas=={pd.__version__}", f"numpy=={np.__version__}",
    f"holidays=={holidays.__version__}", f"matplotlib=={matplotlib.__version__}",
    f"joblib=={joblib.__version__}"]) + "\n")
for f in sorted(SPACE_DIR.iterdir()):
    print(f"{f.name:<22} {f.stat().st_size / 1e6:6.2f} MB")

# %% [markdown]
# ### 11.2 The Gradio app (`hf_space/app.py`)

# %%
# %%writefile hf_space/app.py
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

# %% [markdown]
# ### 11.3 Test the app's prediction function here, before deploying

# %%
import gradio as gr
import app
importlib.reload(app)
summary, fig_fc, table_fc, fig_share = app.predict_day("2010-02-10")
print(summary)
display(table_fc.head(24))

# %%
# README.md with the settings Hugging Face Spaces needs (SDK, versions, entry file)
(SPACE_DIR / "README.md").write_text(f"""---
title: Household Energy Forecast
emoji: ⚡
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: {gr.__version__}
python_version: "{sys.version_info.major}.{sys.version_info.minor}"
app_file: app.py
pinned: false
license: cc-by-4.0
---

Day-ahead (24 h) electricity forecast with a 90% uncertainty band, hourly level and sub-meter shares.
Data: UCI Individual Household Electric Power Consumption (id 235), CC BY 4.0.
Try 2010-02-10, 2010-05-16, 2010-08-15 or 2010-11-26.
""")
print(sorted(p.name for p in SPACE_DIR.iterdir()))

# %% [markdown]
# ### 11.4 Deploy on Hugging Face Spaces (from the browser, free)
# 1. Create a free account on https://huggingface.co, then **New → Space**. Pick a name and the **Gradio** SDK,
#    and keep the free CPU hardware.
# 2. In the Space: **Files → Add file → Upload files**, upload every file of the `hf_space/` folder:
#    `app.py`, `features.py`, `model.joblib`, `history_hourly.csv`, `requirements.txt`, `README.md`.
#    (On Colab, download them from the file panel on the left.)
# 3. Wait for the build (a few minutes), then test the example dates. Copy the public link into the header.

# %% [markdown]
# ## 12. Conclusion
# **Summary of results (test set: Jan–Nov 2010, never used for training or tuning)**
#
# | Task | Best model (chosen by CV) | Test score | Reference |
# |---|---|---|---|
# | A. 24h forecast | SVR (RBF, direct multi-output) | MAE 0.420 kWh/h | "same as yesterday" 0.557 (−25%), mean profile 0.518 (−19%) |
# | 90% interval | LightGBM quantile (α = 0.05 / 0.95) | coverage 86.7%, width 1.60 kWh | target 90% |
# | B. hourly level | XGBoost | macro F1 0.518 | random 0.241; forecast + thresholds 0.474 |
# | C. sub-meters | KNN (multi-output) | MAE 0.158 kWh/h | training mean 0.199 |
#
# **What we learned**
# - All tuned models clearly beat the baselines, but they are close to each other: the limit is the
#   **randomness of one household** (a single oven or heater switched on changes the hour), not the model.
#   A smooth model (SVR) did best on the forecast.
# - **Time-based validation matters.** CV scores (2007–2009) and test scores (2010) agree on the best model
#   (SVR) and on the worst ones (decision tree, baselines). A random split would have mixed the future into
#   training.
# - The SVC classifier was trained on the last 12 months only (to keep the CPU time reasonable) and scored
#   lower in CV: less data hurt it more than the RBF kernel helped.
# - **The day-type cluster did not improve the SVR** (MAE 0.4769 with and without). Yesterday's 24 values
#   already contain that information. The clusters remain useful to *understand* the data (section 4).
# - **The uncertainty band is essential:** individual hours can be 3× the forecast (2 May 2010).
#   It is a little too narrow (86.7% instead of 90%); tuning each quantile separately, or calibrating the
#   band on recent errors, would fix this.
# - A **dedicated classifier** (XGBoost) predicts the level better than thresholding the regression forecast.
# - Sub-meters: good for the water heater + AC (MAE 0.28 vs 0.39). Laundry is almost unpredictable a day
#   ahead (no better than its mean): when the washing machine runs is a human decision.
#
# **Limits:** one house near Paris, 2006–2010, no weather data. Not transferable to other homes without
# retraining. For larger grids, temperature forecasts would be the most useful extra feature.
#
# **How AI tools were used:** an AI assistant (Claude) helped plan the project and write and debug code.
# Every step was checked, run and can be explained line by line by the team.

# %%
print(f"Notebook total run time: {(time.time() - NOTEBOOK_START) / 60:.1f} minutes")
