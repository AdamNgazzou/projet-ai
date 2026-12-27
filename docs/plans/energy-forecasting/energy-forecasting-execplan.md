# Energy Demand Forecasting: ExecPlan

**Status (2026-12-28):** Done locally and merged (PR #1). Waiting on the owner: Hugging Face upload, Colab share, team names.

## Purpose

Deliver **Project 2: Energy Demand Forecasting** from *ML_Projects_Bachelor3.pdf* (Horizon University, Dr. Asma Mansour).
The project forecasts a household's electricity consumption for the next 24 hours to help plan production. Finished means four things:

1. A **Colab notebook** that runs top to bottom without errors, on CPU, with fixed seeds and clear sections. Its header gives the dataset link, the HF app link and a short description.
2. A **Gradio app** (in `hf_space/`, ready to upload to Hugging Face Spaces). For a chosen day it shows the 24-hour forecast with its uncertainty band, the predicted level (Low / Medium / High / Peak) of each hour, and the share of each sub-meter.
3. A one-page **model card** covering purpose, data, results, limits and risks.
4. **Presentation notes**: problem, data, the models tried, results, and how AI tools were used.

## Non-goals

- Projects 1, 3 and 4.
- Deep learning (LSTM and similar). The course covers classical ML, and the laptop has no GPU.
- Publishing to Hugging Face or sharing the Colab notebook. The user does that with their own accounts (hard gate).
- Weather or other external data. The PDF only provides the UCI dataset.

## Context

- **Data:** UCI *Individual Household Electric Power Consumption* (id 235, CC BY 4.0), https://archive.ics.uci.edu/dataset/235. It has about 2.07M minute rows from Dec 2006 to Nov 2010, with about 1.25% missing (`?`).
  - Columns: `Global_active_power` (kW), `Global_reactive_power`, `Voltage`, `Global_intensity`.
  - Sub-meters 1, 2 and 3 are measured in Wh per minute: sub 1 = kitchen, sub 2 = laundry, sub 3 = water heater and AC.
- **Machine:** CPU only (integrated GPU), 8 cores, 5.7 GB RAM (about 2.6 GB free). Colab's free CPU runtime is similar. Every step must fit in this budget.
- **Course requirements** (PDF p.1) must all appear:
  - Pipeline/ColumnTransformer with no leakage
  - a baseline, the course models (linear, KNN, SVM, tree, RF) and boosting (XGBoost, LightGBM)
  - GridSearch or RandomizedSearch with the right CV
  - PCA, t-SNE, K-means and DBSCAN with an interpretation of each group
  - SHAP or permutation importance, plus 3 individual predictions explained
  - one results table (params, CV score, test score)
  - a joblib model, a Gradio app and HF deployment
  - a clean notebook and a model card
- **Project-specific requirements** (PDF p.2):
  - multi-step 24h forecast
  - hourly level classification (Low / Medium / High / Peak)
  - multi-output regression of the 3 sub-meters
  - clustering of daily load curves (K-means and hierarchical), with the cluster used as a forecast feature
  - abnormal days found with DBSCAN or Isolation Forest
  - TimeSeriesSplit, lag and rolling features, LightGBM quantile intervals, multi-step ML forecasting
- **Rules:** cite reused code. AI use must be disclosed, and the user must be able to explain every line, so the code stays plain, commented and free of clever abstractions.
- **Highest risk:** temporal data leakage, and an app that breaks on HF because of version drift.

## Solution shape

- **Hourly resampling first.**
  - Global power: hourly mean in kW, which equals kWh for that hour.
  - Sub-meters: hourly sum in Wh, divided by 1000 to give kWh. "Other" = global minus (sub 1 + sub 2 + sub 3).
  - Fill short gaps (≤ 3 h) by time interpolation. Days with longer gaps are dropped from the daily datasets.
- **Chronological split.** Train: 2006-12-16 → 2009-12-31. Test: 2010-01-01 → 2010-11-26, about 330 days and never touched during tuning. CV uses `TimeSeriesSplit(n_splits=5)` on train only.
- **Day-ahead, direct multi-output forecasting.** One sample per day *D*:
  - Features are known at midnight before *D*: the previous day's 24 hourly values (lags), rolling 7-day mean and std, the same weekday last week, and calendar features for *D* (weekday, weekend, month as sin/cos, holiday flag for France).
  - The target is the 24 hourly values of *D*.
  - Strategy: direct multi-output. Native multi-output for Ridge, KNN, DT and RF; `MultiOutputRegressor` for SVR, XGBoost and LightGBM.
  - Baselines: "same as yesterday" (seasonal naive) and the training mean profile.
- **Cluster as a feature without leakage.** A small custom transformer `DayTypeClusterer` runs K-means on the lag-profile columns inside the Pipeline. It is fitted only on the training fold and outputs a one-hot day type for the previous day.
- **Uncertainty.** LightGBM `objective="quantile"` at α = 0.05, 0.5 and 0.95, per horizon, gives a 90% band. Evaluated by test coverage and mean width.
- **Classification.** One row per hour, with hourly features known day-ahead: lags ≥ 24 h, calendar, hour.
  - Level thresholds are the training-set quartiles of hourly consumption, computed on train only. Low < Q1 ≤ Medium < Q2 ≤ High < Q3 ≤ Peak.
  - Metric: macro F1. Models: Dummy, LogReg, KNN, SVC (subsampled if slow), DT, RF, XGB, LGBM. Class weights are reviewed.
- **Sub-meters.** Multi-output regression of the hourly kWh of sub 1–3 on the same hourly features. Metric: MAE per output and on average.
- **Explainability.** SHAP TreeExplainer on the best tree model for the evening peak horizon, plus permutation importance on test. 3 individual days explained with waterfall plots: a normal weekday, a weekend, and an abnormal day.
- **One path for code.** The notebook is the source. Cells use `%%writefile` to write `hf_space/features.py` and `hf_space/app.py`, generate `hf_space/requirements.txt` pinned to the library versions that trained the model, and `joblib.dump` the bundle to `hf_space/model.joblib`. The app ships a small hourly history CSV so it can build features for any date in the data range.
- **Not added:** no MLflow, no config framework, no package structure, no recursive-vs-direct study beyond one line in the notes.

## Interfaces and data shapes

- `hf_space/model.joblib` holds a dict with these keys: `forecaster`, `quantile_models` {0.05, 0.5, 0.95}, `level_classifier`, `level_thresholds`, `submeter_model`, `feature_columns`, `train_end`, `versions`.
- `hf_space/history_hourly.csv` has the columns `datetime, global_kwh, sub1_kwh, sub2_kwh, sub3_kwh`.
- `features.py` exposes `make_daily_features(hourly_df, day) -> 1-row DataFrame` and `make_hourly_features(hourly_df, day) -> 24-row DataFrame`.
- `app.py` exposes `predict_day(date_str) -> (figure, levels_df, shares_figure)`, wired to Gradio Blocks.

## Plan of work

Each unit ends with its proof and a local commit. Commits carry no AI co-author trailer, at the user's request.

| Unit | Work | Proof |
|---|---|---|
| U0 | Run `git init`; create `.venv` and `requirements-dev.txt`; add `.gitignore` (data/, .venv, outputs); write this plan and GOAL.md | `python -c "import sklearn, lightgbm, xgboost, shap, gradio"` succeeds |
| U1 | Notebook §1–2: download the zip to `data/`, load (float32, `?`→NaN), resample hourly, handle gaps, EDA plots (daily, weekly and yearly seasonality, sub-meter mix) | Hourly frame covers 2006-12-16..2010-11-26; no NaN after gap handling; peak RAM < 2 GB |
| U2 | §3: calendar, lag and rolling features; daily and hourly datasets; train/test split | `tests/test_features.py`: features for day D are unchanged when data from D onward is altered; train max < test min |
| U3 | §4 unsupervised: normalized daily curves → PCA (variance explained) and t-SNE; K-means (k by elbow and silhouette) and Ward hierarchical (dendrogram); groups interpreted against weekday/month; DBSCAN and IsolationForest on abnormal days, inspected | Each cluster has a written interpretation; abnormal days listed with dates and a reason |
| U4 | §5 forecasting: baselines and 7 models in Pipelines; RandomizedSearchCV with TimeSeriesSplit; results table; ablation with and without the cluster feature | Results table has every model (params, CV MAE, test MAE/RMSE); best beats seasonal naive on test MAE |
| U5 | §6 quantile LightGBM, 90% band | Test coverage reported, target 85–95%; band plotted for 3 test days |
| U6 | §7 level classification and its results table | Best macro F1 > Dummy; confusion matrix |
| U7 | §8 multi-output sub-meters and its results table | Best average MAE < training-mean baseline |
| U8 | §9 SHAP, permutation importance, 3 explained predictions | Plots render; each of the 3 explanations has a written sentence |
| U9 | §10 export: bundle, `features.py`, `app.py`, `requirements.txt`, history CSV; local Gradio test | `tests/test_app.py` passes (shapes; lower ≤ median ≤ upper; shares sum to 100%); app answers via `gradio_client`; clean venv from `hf_space/requirements.txt` loads the model and predicts |
| U10 | Notebook header, conclusion, `MODEL_CARD.md`, `docs/presentation-notes.md` (including how AI was used), upload instructions | Full fresh-kernel run `jupyter nbconvert --execute` passes on this laptop in < 25 min; two runs give identical metrics |

## Testing checkpoint

- **Touched surfaces:**
  - data pipeline (temporal)
  - model training and selection
  - serialized model and app (deployment)
- **Risk class:** high for leakage and reproducibility (grade-critical); medium for deployment drift.
- **Required validation:**
  - leakage unit tests (U2)
  - a full notebook execution in a fresh kernel (U10)
  - a seed reproducibility rerun
  - app unit and smoke tests, plus a clean-venv load test (U9)
- **Deferred validation:** live HF Space check, which the user runs after uploading. The app README lists 3 example dates to try.
- **Release smoke:** after upload, open the Space and run the 3 example dates. Each must show a band, a levels table and a shares chart.

## Idempotence and recovery

- The download is cached in `data/` and skipped if the zip already exists. Notebook cells can be re-run from the top.
- `hf_space/` is regenerated in full by the notebook, so never hand-edit generated files. Edit the notebook source (`energy_forecasting.py`, jupytext percent format) and convert it to `.ipynb`.

## Open decisions

- **Team member names in the notebook header.** Recommendation: leave a placeholder for the user to fill in.
- **HF username / Space name.** The user picks it at upload time. The notebook header carries a placeholder link.

## Progress

- [x] U0: repo, venv, plan, goal (commit 5c62365).
- [x] U1–U3: data, hourly resampling, EDA, features, time split, unsupervised analysis. 7 feature/leakage tests pass.
- [x] U4: Task A. SVR best (CV MAE 0.4769, test 0.4201 vs naive 0.5573, −25%). The day-type ablation shows no gain.
- [x] U5: quantile LightGBM. Test coverage 86.7%, width 1.60 kWh (inside the 85–95% target).
- [x] U6: Task B. XGBoost macro F1 0.518 vs Dummy 0.241.
- [x] U7: Task C. KNN MAE 0.158 vs mean 0.199.
- [x] U8: permutation importance, SHAP beeswarm, 3 waterfall plots, with written interpretations.
- [x] U9: `hf_space/` generated; 9 app contract tests pass.
- [x] U10:
  - The final fresh-kernel run passed in 14.8 min, and its metrics are identical to the previous run (36 lines compared).
  - A clean venv built only from `hf_space/requirements.txt` + gradio 6.34 served the app over HTTP, and `gradio_client` calls passed.
  - README, MODEL_CARD.md and presentation notes are written. The code is merged as PR #1; the docs follow in PR #2.

**Resume here:** nothing left for the agent. The owner should:
1. fill in the team names
2. upload `hf_space/` to a Gradio Space and put its link in the notebook header (cell 1)
3. open the notebook in Colab, run it, and share the view link

## Surprises and discoveries

- The network is about 50 KB/s, and the `xgboost` Linux wheel pulls in roughly 300 MB of `nvidia-nccl`. The first install took more than 20 minutes. An interrupted pip left `httpx`/`httpx2` half-written ("Version: None"), so the venv was recreated from the pip cache.
- `unzip` is not installed. The notebook reads the zip directly with pandas.
- The first full run took 31 min on 8 cores (too slow for Colab's 2 cores). Per-cell timing (`tools/run_notebook.py`) found three hotspots:
  - multi-output XGBoost: 446 s, because it grows 24 trees per round; the `multi_output_tree` strategy was no faster
  - tuning each quantile separately: 336 s
  - RBF SVC on 26k rows: 447 s

  After the fixes, the run takes 13.5 min.
- Household hourly consumption is very noisy. All tuned models land within about 10% of each other; the "mean profile" baseline beats "same as yesterday".

## Decision log

- 2026-12-27: Day-ahead direct multi-output, chosen over recursive one-step. It matches day-ahead production planning, trains fast on CPU, and fits the daily cluster feature naturally.
- 2026-12-27: Direct zip download with pandas instead of `ucimlrepo`. It uses less memory and is faster, and the source is the same UCI dataset (cited).
- 2026-12-27: The notebook generates `hf_space/` so that there is one source of truth and pinned versions.
- 2026-12-28: The quantile models reuse the LightGBM hyperparameters already tuned with TimeSeriesSplit and change only the loss. This cost about 4 points of coverage (91.2% → 86.7%), still within target, and saves about 5 min.
- 2026-12-28: The SVC is tuned on the last 12 months of training only, documented in the notebook (CV macro F1 fell 0.45 → 0.36; it was not the best model either way).
- 2026-12-28: The notebook lives at the repo root, so `data/` and `hf_space/` paths are the same locally and on Colab.

## Outcomes and retrospective

**Shipped:**
- a notebook covering every common requirement (PDF p.1) and every Project 2 item (p.2)
- `hf_space/` (a tested Gradio app with pinned requirements)
- tests, a model card, presentation notes

**Final test scores:**

| Output | Model | Test score | Reference |
|---|---|---|---|
| 24h forecast | SVR | MAE 0.420 | naive 0.557 (−25%) |
| 90% band | LightGBM quantile | coverage 86.7% | target 90% |
| Hourly levels | XGBoost | macro F1 0.518 | 0.241 |
| Sub-meters | KNN | MAE 0.158 | 0.199 |

**Not done (needs the owner):**
- the live HF deploy and its smoke test
- Colab sharing
- team names

**Possible follow-ups (not required by the assignment):**
- tune each quantile, or calibrate the band, to reach 90% coverage
- try the SVC on the full training set if a faster CPU is available
