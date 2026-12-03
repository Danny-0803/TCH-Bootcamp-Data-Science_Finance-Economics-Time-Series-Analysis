# Finance & Economics Time-Series Analysis

**TCH Bootcamps: Data Science group project, NYU, Fall 2026**
Team: Danny Sharma, Mohit Gangwani, Riya Sistu, Joe

We look at how US stock markets and the economy moved together from 2020 to 2026 and try to forecast them: daily returns and volatility for the S&P 500, NASDAQ and Dow Jones, and monthly inflation, unemployment and the Fed funds rate. We compare 17 models, from "tomorrow = today" up to VAR and LSTM/GRU, on the same walk-forward test period, and wrap it all in a Streamlit dashboard.

---

## Headline results

| Question | Answer |
|---|---|
| Can we predict tomorrow's stock return? | **No.** The best ARMA model by AIC is ARIMA(0,0,0), basically a constant. The best models are within 1% of "predict zero". |
| Can we predict volatility? | **Yes.** GRU is 19-24% better than naive on all 3 indices (its 95% bands are too narrow, though). A simple Ridge (HAR) model is 12-13% better. |
| Which macro variable is most predictable? | **The Fed funds rate.** VAR and ARIMA beat naive by about 34%, because the Fed moves in steady, telegraphed steps. |
| Inflation and unemployment? | "Same as last month" is hard to beat. The 2026 inflation jump came from oil, which nothing in the data saw ahead of time. |
| How do rate shocks spread? | A surprise rate hike lowers inflation by about 0.5 points over 12 months (VAR impulse response), and rate changes Granger-cause both inflation (p = 0.027) and S&P returns (p = 0.043). |

Test period: **Jan 2024 to Oct 2026**, walk-forward (models only see data from before the day or month they predict).

### Test RMSE, daily volatility (next 20 trading days, annualized)

| Model | S&P 500 | NASDAQ | Dow Jones |
|---|---|---|---|
| **GRU** | **0.067** | **0.079** | **0.052** |
| LSTM | 0.069 | 0.084 | 0.056 |
| Ridge (HAR-style) | 0.073 | 0.088 | 0.059 |
| Random Forest | 0.074 | 0.095 | 0.062 |
| XGBoost | 0.074 | 0.089 | 0.062 |
| EWMA (RiskMetrics) | 0.080 | 0.096 | 0.065 |
| Naive (last 20-day vol) | 0.084 | 0.100 | 0.069 |

### Test RMSE, monthly macro (1 month ahead)

| Model | Fed funds | Inflation | Unemployment |
|---|---|---|---|
| **VAR** | **0.066** | 0.322 | 0.134 |
| ARIMA | 0.067 | 0.350 | 0.112 |
| XGBoost | 0.078 | 0.342 | 0.115 |
| Ridge | 0.081 | 0.323 | 0.113 |
| Naive (last month) | 0.101 | 0.291 | **0.104** |
| GRU | 0.180 | **0.280** | 0.128 |
| Seasonal naive | 0.751 | 1.094 | 0.320 |

Full table with MAE, RMSE, MAPE, direction accuracy, interval coverage and skill vs naive: `results/metrics.csv`. Notebook 07 has the charts.

---

## Data

The dataset in the brief (Finance & Economics, 2000-2008) turned out to be synthetic. The values are random noise, no columns correlate, and index prices don't match real history. So we built our own real dataset with the same columns, covering **Jan 2020 to Oct 2026**:

| File | What it is |
|---|---|
| `data/raw/finance_economics_daily.csv` | Daily OHLCV for S&P 500, NASDAQ, Dow Jones (Yahoo Finance) with macro columns merged in, 5,133 rows |
| `data/raw/finance_economics_monthly.csv` | Same, rolled up to month end |
| `data/raw/macro_raw_D.csv` | Daily: Fed funds rate, USD/EUR, USD/JPY, WTI oil (FRED) |
| `data/raw/macro_raw_M.csv` | Monthly: inflation, CPI, unemployment, consumer sentiment, real estate index, retail sales, consumer spending (FRED) |
| `data/raw/macro_raw_Q.csv` | Quarterly: GDP growth, government debt, corporate profits, business loan delinquency (FRED) |
| `data/raw/events.csv` | 16 key market and policy events (COVID crash, first hike, SVB, tariffs...) |

Things we found and fixed while cleaning (notebook 01):
- **Look-ahead bias in the merged file.** It put each month's macro value on every day of that same month, even though the number is only published the following month. We rebuilt every macro column from the raw files with **publication lags** (daily = 1 day, monthly = 1 month, quarterly = 1 quarter).
- The merged file's inflation is off by up to 0.4 points in 2026. We use the raw CPI-based series.
- The Oct 2025 government shutdown left CPI and unemployment missing for one month, so we interpolated.
- One zero-volume glitch, and weekend/holiday gaps in FX and oil, were forward-filled.
- COVID and April 2025 outliers are real, so we kept them (clipped only as ML features).

---

## How the brief maps to our work

| Brief requirement | Where |
|---|---|
| Structure, time range, missing values, anomalies, outliers | `01_data_cleaning` |
| Interpolation / forward-backward fill, aligning daily-monthly-quarterly | `01_data_cleaning` |
| Returns, moving averages, volatility, spreads, lags | `03_feature_engineering` |
| Log returns, differencing, seasonal adjustment, stationarity tests (ADF/KPSS) | `02_eda`, `03_feature_engineering` |
| Long-term trends, seasonal patterns, decomposition (STL) | `02_eda` |
| Correlation matrices, cross-correlation plots | `02_eda` |
| Baseline + ML univariate forecasting | `04_baselines_arima_ml` |
| VAR (multivariate) | `05_var_model` |
| LSTM / GRU | `06_lstm_gru` |
| MAE, RMSE, MAPE; compare across indicators; rank by accuracy & interpretability | `07_evaluation_insights` |
| Actual vs predicted with confidence intervals, heatmaps | `04`, `05`, `07` |
| Interactive dashboard with variable / period / horizon filters | `dashboard/app.py` |

---

## Project structure

```
.
├── data/
│   ├── raw/                     our datasets (see table above)
│   └── processed/               made by notebooks 01 and 03
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_baselines_arima_ml.ipynb
│   ├── 05_var_model.ipynb
│   ├── 06_lstm_gru.ipynb
│   └── 07_evaluation_insights.ipynb
├── src/
│   └── utils.py                 shared loading, metrics and prediction format
├── results/
│   ├── preds_*.csv              every test prediction from every model
│   ├── metrics.csv              the full scoreboard
│   ├── outlook_arima.csv        1-12 month ARIMA outlook used by the dashboard (notebook 07)
│   └── figures/                 all charts (png)
├── dashboard/
│   ├── app.py                   Streamlit app
│   └── static/fonts/            fonts used by the dashboard
├── .streamlit/config.toml       dashboard theme (colors, fonts, light + dark)
├── requirements.txt
└── README.md
```

Every modelling notebook saves its predictions in the same long format (`date, freq, target, series, model, actual, pred, lower, upper`), so notebook 07 and the dashboard just read `results/preds_*.csv`.

---

## How to run

```bash
git clone https://github.com/Danny-0803/TCH-Bootcamp-Data-Science---Finance-Economics-Time-Series-Analysis.git
cd TCH-Bootcamp-Data-Science---Finance-Economics-Time-Series-Analysis
pip install -r requirements.txt
```

**Dashboard** (works right away, results are already in the repo, and it only needs pandas, numpy, plotly and streamlit):
```bash
streamlit run dashboard/app.py
```

**Notebooks:** run them in order, 01 to 07. Each one reads what the previous ones saved. Run times on a laptop: 04 takes about 3 minutes, 06 about 5 minutes, the rest under a minute.

Dashboard pages (the brief asks for filters for variables, time periods and forecast horizons, so each page has those):
1. **Insights**: the 5 main findings, with every number read live from `results/metrics.csv`
2. **Explore**: pick variables (monthly macro or daily markets) and a time period (1Y / 3Y / 5Y / Max or a slider), with correlations of monthly changes
3. **Forecasts**: pick a target, index, models and time period, and see actual vs predicted with a 95% interval. The best model is highlighted
4. **Scoreboard**: RMSE / MAE / MAPE / skill vs naive for every model, with the winner highlighted
5. **Outlook**: ARIMA forecast for any macro variable, with a 1-12 month horizon slider and 80% / 95% bands (fitted in notebook 07, so the dashboard itself doesn't need statsmodels)

Every chart has a one-line takeaway title and named axes. It follows your system light/dark setting (or switch it in the menu at the top right, then Settings); colors were checked for contrast in both. Fonts (Inter Tight for headings, JetBrains Mono for text, both under the SIL Open Font License) ship in `dashboard/static/fonts`, so it looks the same offline.

---

## Methods in short

- **Targets:** next-day log return and next-20-day realized volatility (daily, for each index), and the inflation / unemployment / Fed funds level next month (monthly).
- **Split:** train on 2020-2023, test on 2024 to Oct 2026. Never random.
- **Walk-forward:** ARIMA/SARIMAX/VAR refit every month (monthly). Daily ARIMA keeps its training parameters and filters through the test days. ML models refit every quarter (daily) or every month (monthly). Volatility targets respect a 20-day gap so no future data leaks into training.
- **Baselines:** naive, zero/random walk, historical mean, moving averages (7/30 day, 3 month), seasonal naive, EWMA (RiskMetrics).
- **Statistical:** ARIMA with order picked by AIC, SARIMAX with lagged macro inputs, VAR on monthly changes with Granger tests, impulse responses and variance decomposition.
- **ML:** Ridge, Random Forest, XGBoost on 28 engineered features (lagged returns, MA gaps, 5 volatility measures, high-low range, volume, real interest rate, oil/FX changes, calendar, event flags).
- **Deep learning:** LSTM and GRU, 30-day (daily) / 6-month (monthly) windows, 32 units, dropout, early stopping, each averaged over 3 random seeds.
- **Metrics:** MAE, RMSE, MAPE, plus direction accuracy for returns (MAPE is meaningless near zero), interval coverage, and % improvement over naive.

---

## Team and contributions

Work was split evenly: each person owns two parts of the project end to end (code, charts and write-up).

| Member | GitHub | Owns |
|---|---|---|
| **Riya Sistu** | [@riyasistu9](https://github.com/riyasistu9) | `01_data_cleaning`: data audit, missing values, publication-lag alignment, outlier analysis<br>`06_lstm_gru`: LSTM and GRU models for returns, volatility and macro, seed averaging |
| **Joe** | [@WebXoX](https://github.com/WebXoX) | `02_eda`: trends, regimes, STL decomposition, stationarity tests, correlation and cross-correlation<br>`dashboard/app.py`: Streamlit dashboard |
| **Danny Sharma** | [@Danny-0803](https://github.com/Danny-0803) | `03_feature_engineering`: 28 daily features, targets, monthly lag features<br>`05_var_model`: VAR, Granger causality, impulse responses, FEVD |
| **Mohit Gangwani** | [@Mohit555000](https://github.com/Mohit555000) | `04_baselines_arima_ml`: baselines, ARIMA/SARIMAX, Ridge, Random Forest, XGBoost<br>`07_evaluation_insights`: scoreboard, model ranking, insights |

Shared by everyone: building the dataset (`data/raw`), `src/utils.py`, the midpoint deck and the final presentation.

---

## Limitations and next steps

- 2020-2026 is short and unusual (pandemic, 40-year inflation high, tariff shock). With only 33 test months, small differences between monthly models aren't statistically meaningful.
- Macro data is the latest revised version, not what was known in real time.
- The LSTM/GRU are trained once and not refit during the test period.
- 95% intervals for Fed funds and unemployment were too wide (97-100% coverage), because they learned their uncertainty from the turbulent 2020-2023 period.
- The LSTM/GRU 95% bands for volatility are too narrow (56-80% coverage). They were sized on calm 2023 and missed the 2025 tariff shock. The dashboard flags this wherever those bands are shown.

Next: add GARCH and the VIX for volatility, a longer macro history (FRED-MD back to 1959), real-time vintage data, and a recession probability model.
