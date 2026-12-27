# Presentation notes (15 min + live demo)

Suggested slide order with timings. Figures come from the executed notebook.

1. **Problem (1 min).** Producers must plan tomorrow's electricity production hour by hour. Too little production means blackouts or expensive peaks; too much is wasted. Our goal: forecast one household's next 24 hours, with an uncertainty band, the level of each hour, and which appliances use the energy.

2. **Data (1.5 min).** UCI dataset 235: 2 million minutes, Dec 2006 to Nov 2010, CC BY 4.0. Show the §2.4 figure: yearly seasonality (winter high, August dip), and the daily morning and evening peaks. About 1.25% of the minutes are missing; we resampled to hourly values and interpolated only short gaps.

3. **Set-up and no leakage (2 min).** Day-ahead: at midnight, predict the 24 hours of the next day (direct multi-output). Features use only the past: lags, the same weekday last week, 7-day rolling stats, calendar.
   - Time split: train 2007–2009, test 2010.
   - `TimeSeriesSplit` for tuning (show the fold figure).
   - Everything is inside a Pipeline/ColumnTransformer.
   - Unit tests check that changing the future does not change the features.

4. **Unsupervised (2.5 min).**
   - PCA: PC1 = how much energy, PC2 = at home at midday or not. t-SNE: summer and weekends form their own regions.
   - K-means gives 4 day types: workday, at home during the day, big winter/weekend day, low/summer day. Hierarchical clustering agrees on the low days (ARI 0.39 overall); the groups have soft boundaries.
   - Isolation Forest and DBSCAN flag very high winter days (holidays at home) and days with unusual night consumption.
   - The day type was used as a feature but did not improve the SVR. That is an honest negative result.

5. **Many models (3 min).** Show the results table (§10).
   - Baselines: same as yesterday 0.557, mean profile 0.518.
   - Ridge, KNN, SVR, tree, random forest, XGBoost and LightGBM, each tuned with RandomizedSearchCV.
   - Best: **SVR, MAE 0.420**, 25% better than "same as yesterday". The tuned models are close to each other; the noise of one house is the limit.

6. **Uncertainty (1 min).** LightGBM quantile regression at 5% and 95%: coverage 86.7%, a little under the 90% target. Show the 3-day band plot.

7. **Classification and sub-meters (1.5 min).**
   - Levels: XGBoost macro F1 0.52 vs 0.24 random. It beats "forecast + thresholds" (0.47). "High" is the hardest class.
   - Sub-meters: KNN, MAE 0.158 vs 0.199. The water heater is predictable; laundry is not, because it is a human decision.

8. **Explainability (1.5 min).** Global drivers: season, the last 7 days, weekend, yesterday evening. SHAP waterfall plots for 3 days: normal weekday, Sunday, and the worst error (2 May 2010), which nothing in the past announced. That is why the band matters.

9. **Live demo (1 min).** Open the Hugging Face Space and try these dates:
   - 2010-02-10: winter weekday. Forecast 34.1 kWh, actual 32.4, all 24 hours inside the band.
   - 2010-05-16: Sunday. Forecast 27.4 kWh, actual 35.0, 19/24 hours inside the band. An honest miss: an unexpectedly busy evening.
   - 2010-08-15: August holidays. The model expects a quiet day (10.1 kWh, peak level only "Low"); actual 17.6, still 24/24 inside the band.
   - 2010-11-26: the day after the data ends, a true forecast (27.0 kWh).

10. **Limits, risks and AI use (1 min).** One house, no weather data, privacy of load curves, drift. AI use: Claude helped plan and write code; we checked and ran everything and can explain every line.

## Likely questions (prepare individual answers)
- Why not shuffle in cross-validation? → It leaks the future; the folds must respect time.
- Why MAE? → It is in kWh, easy to explain, and robust to rare spikes. RMSE is also reported.
- Why direct and not recursive multi-step? → Recursive feeds its own errors back 24 times. Direct is one model per horizon (or one multi-output model).
- Why are the quartile thresholds computed on train only? → Computing them on all data would leak test information.
- Why did the SVR win over boosting? → Small data (about 1,000 days) and noisy targets favour a smooth model. Boosting was close and better on the classification task.
- What is the pinball loss? → An asymmetric absolute loss that makes a model learn a quantile.
- What does a SHAP value mean? → It is the contribution of one feature that moves the prediction away from the average prediction. The contributions add up exactly to the prediction.
