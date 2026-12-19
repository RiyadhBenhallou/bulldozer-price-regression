# Predicting the Sale Price of Bulldozers

A machine learning regression project using `RandomForestRegressor` to predict the auction sale price of bulldozers, based on the Kaggle [Blue Book for Bulldozers](https://www.kaggle.com/c/bluebook-for-bulldozers) competition.

## Project Structure

```text
bulldozer-competition/
├── bulldozer-price-regression.ipynb   # Main EDA, preprocessing, modeling, and evaluation notebook
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Excludes large CSV data, checkpoints, and local artifacts
└── README.md
```

> **Note:** `TrainAndValid.csv` (~120 MB) is intentionally excluded from version control via `.gitignore`.

## Getting Started

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd bulldozer-competition
   ```

2. **Install dependencies**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Download the dataset**
   Download `TrainAndValid.csv` from the [Kaggle Blue Book for Bulldozers competition](https://www.kaggle.com/c/bluebook-for-bulldozers/data) and place it in the project root directory.

4. **Run the notebook**
   ```bash
   jupyter notebook bulldozer-price-regression.ipynb
   ```
   If running locally instead of Google Colab, update the data ingestion cell to read directly from `TrainAndValid.csv` rather than mounting Google Drive.

## Workflow Overview

1. **Data Ingestion & EDA** — Load and explore the historical bulldozer sales dataset, sorted chronologically by `saledate`.
2. **Preprocessing** — Convert object/string features to categorical types, impute missing values, and encode categories numerically via a reusable pipeline function.
3. **Baseline Modeling** — Train a `RandomForestRegressor` evaluated with MAE, R², and RMSLE (`root_mean_squared_log_error`).
4. **Feature Importance & Tuning** — Analyze feature importances, tune hyperparameters with `RandomizedSearchCV`, and compare the tuned and full-data models against the baseline.
