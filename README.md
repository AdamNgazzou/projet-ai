# ⚡ Energy Demand Forecasting: the next 24 hours, hour by hour

[![Live app on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20app-Hugging%20Face%20Spaces-yellow)](https://huggingface.co/spaces/AdamNgazzou/energy_forecasting)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AdamNgazzou/projet-ai/blob/main/energy_forecasting.ipynb)
[![Dataset: UCI 235](https://img.shields.io/badge/data-UCI%20%23235%20(CC%20BY%204.0)-blue)](https://archive.ics.uci.edu/dataset/235)

[![Watch the 1-minute project video](docs/video-thumbnail.jpg)](docs/energy_forecasting_video.mp4)
<sub>🎬 **[Watch the 1-minute project video](docs/energy_forecasting_video.mp4)**: data, pipeline, models, results and takeaways, narrated.</sub>

**Machine Learning · Bachelor 3 · Advanced Track, Project 2** (Dr. Asma Mansour, Horizon University)
**Team:** Adam Ngazzou · Yassine Layouni

To plan production, a utility needs to know tomorrow's demand hour by hour. For one household, we forecast the **24 hourly values of the next day**, together with a **90% uncertainty band**. We also predict the **level of each hour** (Low / Medium / High / Peak) and **how the energy splits between the kitchen, the laundry and the water heater + AC**.

We compare many classical ML models, tune them with time-aware cross-validation, explain them with SHAP, and serve the best ones in a Gradio app.

- 🚀 **Live app:** https://huggingface.co/spaces/AdamNgazzou/energy_forecasting
- 📁 **App files:** https://huggingface.co/spaces/AdamNgazzou/energy_forecasting/tree/main
- 📓 **Notebook:** [`energy_forecasting.ipynb`](energy_forecasting.ipynb) runs top to bottom on a CPU
- 📄 **Model card:** [`MODEL_CARD.md`](MODEL_CARD.md)

---

## Results (test set: Jan–Nov 2010, never seen during training or tuning)

| Task | Best model (chosen by CV) | Test score | Baseline | Gain |
|---|---|---|---|---|
| **24-hour forecast** | SVR (RBF), direct multi-output | **MAE 0.420** kWh/h | "same as yesterday" 0.557 | **−25%** |
| **90% uncertainty band** | LightGBM quantile (α = 0.05 / 0.95) | **86.7%** coverage | target 90% | |
| **Hourly level** (4 classes) | XGBoost | **macro F1 0.518** | random 0.241 | **×2.1** |
| **3 sub-meters** | KNN, multi-output | **MAE 0.158** kWh/h | training mean 0.199 | **−21%** |

<details>
<summary><b>All 24h-forecast models (test MAE, lower is better)</b></summary>

| Model | CV MAE | Test MAE |
|---|---|---|
| **SVR** | **0.477** | **0.420** |
| KNN | 0.498 | 0.437 |
| Ridge | 0.498 | 0.437 |
| Random forest | 0.498 | 0.437 |
| XGBoost | 0.500 | 0.432 |
| LightGBM | 0.502 | 0.433 |
| Decision tree | 0.517 | 0.458 |
| Baseline: mean profile | 0.592 | 0.518 |
| Baseline: same as yesterday | 0.636 | 0.557 |

The notebook's section 10 has the full table for all three tasks, with hyperparameters.
</details>

---

## How it works

```mermaid
flowchart LR
    A["2,075,259 minute readings<br/>Dec 2006 – Nov 2010"] --> B["Hourly kWh<br/>short gaps interpolated"]
    B --> C["Features known at midnight<br/>lags · last week · 7-day stats · calendar"]
    C --> D["ColumnTransformer<br/>scale · one-hot · K-means day type"]
    D --> E["Model<br/>tuned with TimeSeriesSplit"]
    E --> F["24h forecast<br/>+ 90% band"]
    E --> G["Hourly level<br/>Low → Peak"]
    E --> H["Sub-meter<br/>shares"]
    F & G & H --> I["Gradio app<br/>on Hugging Face"]
```

| Step | What we did | Why |
|---|---|---|
| **Data** | Minute readings resampled to hourly kWh; gaps ≤ 3 h interpolated, days with longer gaps skipped | The forecast is hourly. We never invent long stretches of data. |
| **Day-ahead set-up** | At midnight, predict the 24 hours of day D in one shot (direct multi-output) | Matches how production is planned. A recursive forecast would pile up its own errors over 24 steps. |
| **Features** | Yesterday's 24 values, the same weekday last week, 7-day mean/std/max, weekday, weekend, French holidays, month (sin/cos) | Only information available at midnight. Unit tests prove the future can't leak in. |
| **Pipeline** | All preprocessing inside a scikit-learn `Pipeline` / `ColumnTransformer` | Scalers and K-means are fitted on the training folds only, so there is **no data leakage**. |
| **Validation** | Train 2007–2009 · test 2010 · `TimeSeriesSplit(5)` for tuning | A shuffled split would let the model see the future. |
| **Models** | 2 baselines + Ridge, KNN, SVR, decision tree, random forest, XGBoost, LightGBM, each tuned with `RandomizedSearchCV` | Compare simple and complex models fairly. |
| **Unsupervised** | PCA, t-SNE, K-means and Ward → 4 day types; Isolation Forest + DBSCAN → abnormal days | Understand the data; use the day type as a feature. |
| **Uncertainty** | LightGBM quantile regression at 5% and 95% | A planner needs a range, not just one number. |
| **Explainability** | Permutation importance, SHAP beeswarm, 3 individual days explained | Check that the model relies on sensible signals. |

### Four day types found by K-means

| Day type | Share of days | kWh/day | Shape |
|---|---|---|---|
| Workday | 37% | ~26 | morning peak, empty at midday, evening peak |
| At home during the day | 22% | ~32 | high plateau from 11h to 16h |
| Big winter / weekend day | 14% | ~42 | high all day, very large evening peak |
| Low day (summer, away) | 28% | ~15 | flat and low |

## What we learned

- **A smooth model wins on noisy data.** All tuned models land within about 10% of each other. The limit is the randomness of one household, not the algorithm.
- **The main drivers are the season, the last 7 days, weekends and yesterday evening**, according to both SHAP and permutation importance.
- **Uncertainty matters.** A single hour can be 3× the forecast (2 May 2010), so the band is part of the answer.
- **An honest negative result:** the day-type cluster feature did not improve the SVR, because yesterday's curve already carries that information.
- **Limits:** one house, 2006–2010, no weather data. The band is slightly narrow (86.7% instead of 90%). See the [model card](MODEL_CARD.md).

---

## Repository

| Path | Content |
|---|---|
| `energy_forecasting.ipynb` | The deliverable notebook (with outputs) |
| `energy_forecasting.py` | Same notebook as text ([jupytext](https://jupytext.readthedocs.io)). Edit this one, then run `jupytext --to ipynb --update energy_forecasting.py` |
| `hf_space/` | **Generated by the notebook**: `app.py`, `features.py`, `model.joblib`, `history_hourly.csv`, pinned `requirements.txt` |
| `tests/` | Leakage tests for the features, and contract tests for the app (16 tests) |
| `tools/run_notebook.py` | Runs the notebook cell by cell, with timings |
| `MODEL_CARD.md` · `docs/presentation-notes.md` | Model card · presentation plan |
| `docs/energy_forecasting_video.mp4` | 1-minute narrated project video, rebuilt with `tools/make_voice.py` → `video_data.py` → `make_video.py` → `make_audio.py` |

## Run it yourself

**On Colab:** click the badge above, then **Runtime → Run all**. It takes about 30–50 min on the free CPU; the dataset is downloaded automatically.

**Locally:**
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python tools/run_notebook.py energy_forecasting.ipynb   # about 15 min on 8 cores
.venv/bin/python -m pytest tests -q                                # 16 passed
cd hf_space && ../.venv/bin/python app.py                          # http://127.0.0.1:7860
```

**Deploy:** upload the files of `hf_space/` to a Gradio Space (Files → Upload files).

## Credits

- **Data:** G. Hébrail & A. Bérard, *Individual Household Electric Power Consumption*, UCI Machine Learning Repository, id 235, CC BY 4.0.
- **AI use:** an AI assistant (Claude) helped plan the work and write and debug the code. The team reviewed, ran and can explain every line.
