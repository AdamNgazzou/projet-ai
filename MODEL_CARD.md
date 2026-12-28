# Model card: Household day-ahead electricity forecast

**Authors:** Adam Ngazzou, Yassine Layouni (Bachelor 3, Horizon University)

## Purpose
This model forecasts the electricity consumption of one household for each hour of the next day, with a 90% uncertainty band. It also predicts each hour's level (Low / Medium / High / Peak) and the split between the three sub-meters.

It is a teaching project (Bachelor 3 Machine Learning, Horizon University), meant to illustrate how a utility could plan production a day ahead. It is **not** a production system.

## Data
- **Source:** *Individual Household Electric Power Consumption*, UCI Machine Learning Repository, id 235 (G. Hébrail, A. Bérard). License CC BY 4.0. https://archive.ics.uci.edu/dataset/235
- **Content:** about 2.07 M one-minute measurements from one house in Sceaux, near Paris, from 16 Dec 2006 to 26 Nov 2010. They cover active power (kW) and 3 sub-meters: kitchen, laundry, and water heater + AC.
- **Preparation:**
  - Resampled to hourly energy (kWh).
  - Hours with fewer than 30 measured minutes are treated as missing. Gaps of 3 h or less are interpolated; days that touch longer gaps are skipped.
  - About 1.25% of the minutes are missing in the raw data.
- **Split (by time):** train 2006-12-24 → 2009-12-31 (1,076 days). Test 2010-01-01 → 2010-11-25 (287 days), used only for the final scores. Tuning used `TimeSeriesSplit(5)` on the training set.

## Models
| Output | Model (best by cross-validation) | Inputs |
|---|---|---|
| 24 hourly values of day D | SVR (RBF kernel), direct multi-output (one SVR per hour) | yesterday's 24 values, same weekday last week, 7-day mean/std/max, calendar (weekday, weekend, French holiday, month), yesterday's K-means day type |
| 90% band | LightGBM quantile regression, α = 0.05 and 0.95 | same |
| Hourly level | XGBoost classifier; levels are the training quartiles (0.33 / 0.80 / 1.60 kWh) | hour, same hour yesterday / last week, 7-day stats, sub-meter lags, calendar |
| 3 sub-meters | KNN regressor (multi-output) | same as the level classifier |

All preprocessing (scaling, one-hot, day-type K-means) is inside scikit-learn Pipelines and is fitted on the training folds only.

## Results (test set, 2010)
| Task | Metric | Model | Baselines |
|---|---|---|---|
| 24h forecast | MAE (kWh per hour) | **0.420** | same as yesterday 0.557 · mean profile 0.518 |
| 90% band | coverage / mean width | **86.7%** / 1.60 kWh | target 90% |
| Hourly level | macro F1 | **0.518** (accuracy 0.52) | random 0.241 · forecast + thresholds 0.474 |
| Sub-meters | MAE (kWh per hour, mean of 3) | **0.158** | training mean 0.199 |

Every model tried (Ridge, KNN, SVM, decision tree, random forest, XGBoost, LightGBM, plus baselines) is listed with its parameters, CV score and test score in section 10 of the notebook.

## Limits
- **One house.** The model learns this family's habits and will not transfer to another home without retraining.
- **Old data (2006–2010) and no weather.** Temperature forecasts would probably be the most useful extra input.
- **Hourly consumption of one household is very noisy.** Single hours can be 3× the forecast (for example 2 May 2010, 19h). The point forecast is only an expected value; use the band.
- **The band is slightly too narrow:** 86.7% coverage instead of 90%.
- **Some outputs are weak:**
  - the "High" level is the hardest to classify (F1 0.42)
  - laundry use is not predictable a day ahead: its MAE is no better than the mean's
- The app can only forecast days inside the data range, plus the day after it ends (26 Nov 2010), because it needs the previous week of real measurements.

## Risks and ethical notes
- **Privacy:** minute-level consumption reveals when people are at home, asleep or away. This public dataset is anonymised. Applying the same method to real customers would need consent and data protection (GDPR).
- **Over-trust:** a planner should not dispatch production on the point forecast alone; the band shows how uncertain it is.
- **Drift:** habits, appliances and prices change. The model should be monitored (MAE, band coverage) and retrained regularly.

## How AI tools were used
An AI assistant (Claude) helped plan the work and write and debug the code. The team reviewed, ran and can explain every step.
