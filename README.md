# VM Cluster CPU Utilization Forecasting

A time-series project that forecasts aggregate cluster CPU utilization and active VM count for the next 2 hours (24 steps of 5 minutes).

## 📌 Project Overview
Cloud teams need short-term workload forecasts to plan capacity. Raw telemetry from 10,000 VMs is aggregated into 134 five-minute time steps. The first 110 are used for training and the last 24 are held out.

**Stack:** Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter

## 🛠️ Workflow
1. **Aggregation:** grouped VM readings by `timestamp` to get `aggregate_cpu_utilization` and `active_vm_count`.
2. **EDA:** done on the training window only.
3. **Baselines:** Naive (last training value) and Moving Average (mean of last 12 training values).
4. **Features:** lags at 5, 10, 15, 30 and 60 minutes (`lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12`).
5. **Models:** Linear Regression and Random Forest, forecasting recursively (each step uses earlier predictions, not actual test values).
6. **Model selection:** 3 rolling windows inside the training data. The test set was not used.
7. **Final model:** Naive.

## 📊 Model Performance (2-hour forecast)

| Model | Validation MAE* | Test MAE | Test RMSE |
| :--- | :---: | :---: | :---: |
| **Naive (selected)** | **0.185** | 0.147 | 0.185 |
| Random Forest | 0.193 | 0.150 | 0.177 |
| Moving Average (12) | 0.231 | 0.123 | 0.161 |
| Linear Regression | 0.698 | 0.161 | 0.202 |

\*Average over 3 windows inside the training data.

**Key takeaway:** on about 11 hours of data, the ML models did not beat a last-value forecast in validation. Moving Average scored best on the test window, but the test set was not used for selection.

![Actual vs Predicted](forecast.png)

All forecasts under-predict the rise in the second hour, so capacity planning should keep a safety headroom above the forecast.

## 🔄 Before and After

| | Before | After |
| :--- | :--- | :--- |
| Final model | Linear Regression | Naive |
| Forecast type | One step ahead, using actual test values as lags | 2 hours ahead, no test values used |
| Linear Regression test MAE | 0.075 | 0.161 |
| Moving Average | Used a single value | Mean of 12 values |
| Model selection | Test scores | Validation inside training data |

The earlier 0.075 came from a 5-minute-ahead setup, so it did not measure the 2-hour forecast.

## 📁 Repository Structure

```text
├── challenge_data.ipynb   # EDA, features, model comparison
├── predict.py             # Creates predictions.csv
├── forecast.png           # Actual vs predicted plot
├── requirements.txt
└── README.md
```

## ▶️ Run

1. Clone the repository.
2. Download `data-v1.tar.gz` from the [challenge release](https://github.com/atomityhq/forecasting-challenge/releases/tag/data-v1) and extract it into `challenge_data/`.
3. Create and activate a virtual environment (Windows):
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
4. Install dependencies: `pip install -r requirements.txt`
5. Generate predictions: `python predict.py`