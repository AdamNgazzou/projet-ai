"""Prepare the real numbers and curves shown in the project video (saved to build/video/data.pkl)."""
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hf_space"))
import app  # noqa: E402  (loads model.joblib and the hourly history)
from features import day_matrices, make_daily_features  # noqa: E402

history = pd.read_csv(ROOT / "hf_space" / "history_hourly.csv", index_col=0, parse_dates=True)
mats = day_matrices(history)
g = mats["global_kwh"]

# Daily totals over the 4 years, and the average weekday / weekend profile
daily_total = history["global_kwh"].resample("D").sum(min_count=24)
weekday_profile = g[g.index.day_of_week < 5].mean().to_numpy()
weekend_profile = g[g.index.day_of_week >= 5].mean().to_numpy()

# Day types: K-means (k=4, seed 42) on the training days, exactly like section 4 of the notebook
train_days = [d for d in g.loc[:"2009-12-31"].index
              if make_daily_features(mats, d) is not None and not g.loc[d].isna().any()]
curves = g.loc[train_days].to_numpy()
km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(curves)
centers = km.cluster_centers_
totals = centers.sum(axis=1)
order = np.argsort(totals)                      # low ... high
low, mid1, mid2, high = order
midday = lambda c: centers[c, 11:17].mean() / centers[c].mean()  # noqa: E731
home, work = (mid1, mid2) if midday(mid1) > midday(mid2) else (mid2, mid1)
names = {work: "Workdays", home: "Home days", high: "Big winter days", low: "Quiet summer days"}
day_types = []
for c in [work, home, high, low]:
    members = np.array(train_days)[km.labels_ == c]
    day_types.append({"name": names[c], "curve": centers[c], "kwh": float(totals[c]),
                      "share": float(len(members) / len(train_days)),
                      "weekend": float(np.mean(pd.DatetimeIndex(members).day_of_week >= 5))})

# The real forecast for a test day, from the deployed models
DAY = pd.Timestamp("2010-02-10")
r = app.forecast_day(DAY)
sub_tot = r["subs"].sum(axis=0)
total = max(r["point"].sum(), sub_tot.sum())
shares = np.append(sub_tot, total - sub_tot.sum()) / total

data = {"daily_total": daily_total, "weekday_profile": weekday_profile, "weekend_profile": weekend_profile,
        "day_types": day_types, "n_train_days": len(train_days),
        "forecast": {"day": DAY, "point": r["point"], "low": r["low"], "high": r["high"],
                     "actual": r["actual"], "levels": r["levels"], "shares": shares}}
out = ROOT / "build" / "video" / "data.pkl"
out.parent.mkdir(parents=True, exist_ok=True)
pickle.dump(data, open(out, "wb"))
for t in day_types:
    print(f"{t['name']:<18} {t['share']:.0%}  {t['kwh']:.1f} kWh/day  weekend {t['weekend']:.0%}")
inside = ((r["actual"] >= r["low"]) & (r["actual"] <= r["high"])).sum()
print("forecast day inside band:", inside, "/24 | shares", shares.round(3))
