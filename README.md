# 🏠 House Price Predictor

An end-to-end machine-learning project that predicts house prices **and tells you how much to trust the prediction**.
Built on the [Kaggle Housing Prices (Ames, Iowa)](https://www.kaggle.com/c/home-data-for-ml-course) dataset.

Beyond a standard "train a model, report MAE" project, it adds four things that make it useful in practice:

| Feature | What it does | Why it matters |
|---|---|---|
| **Calibrated prediction intervals** | Split-conformal prediction gives a price *range* with a ~90% coverage target, with no distributional assumptions | A single number hides uncertainty. A buyer needs "$280k-$340k", not "$310k" |
| **SHAP explanations** | Shows how much each feature pushed this house's price up or down, in % | Makes the model auditable and easy to explain to non-technical people |
| **Renovation what-if simulator** | Estimates the model's valuation change for a bathroom, garage, extra space, quality upgrade | Turns a predictor into a decision tool |
| **Leakage-safe pipeline** | Feature engineering, imputation, encoding and scaling live inside one scikit-learn `Pipeline` | Cross-validation scores are honest, with no train/validation leakage |

It also includes domain feature engineering (`TotalSF`, `HouseAge`, `TotalBaths`, `QualxSF`, ...), automatic model comparison
(Ridge vs Random Forest vs XGBoost with 5-fold CV), a Streamlit web app, and unit tests.

## Quickstart

```bash
git clone <your-repo-url> && cd house-price-predictor
pip install -r requirements.txt

# 1. Put Kaggle's train.csv into data/   (or generate synthetic demo data: python -m housing.demo_data)
# 2. Train: compares models, calibrates intervals, saves models/model.joblib + reports/
python -m housing.train --data data/train.csv

# 3. Launch the app
streamlit run app.py

# 4. Run tests
pytest
```

## How it works

```
raw columns -> HouseFeatures (engineered) -> impute + scale / one-hot -> model (log price)
                                                                      |
                 train / calibration / test split  ->  conformal quantile q on |log error|
                 prediction:  price = exp(pred),   interval = exp(pred ± q)
```

- **Target is log(price)**, so errors are percentages and the interval scales with house value.
- **Three disjoint sets**: *fit* (model selection + training), *calibration* (sets interval width), *test* (untouched, final metrics).
- **Conformal interval**: `q` is the finite-sample-corrected (1-α) quantile of absolute calibration errors.
  Reported `interval_test_coverage` should be close to the 90% target; it is checked on the test set.
- **Explanations**: `shap.Explainer` on the final estimator; values are in log-space, shown as `exp(v)-1` percent effects.

## Results

Trained on the Kaggle Housing Prices (Ames, Iowa) `train.csv`. Metrics are on a held-out test set.

| Metric | Value |
|---|---|
| Best model | XGBoost |
| CV RMSE (log price) | <from metrics.json> |
| Test MAE ($) | 15,939 |
| Test R² | 0.874 |
| 90% interval test coverage | 91.8% |

![App screenshot](reports/app.png)
![Predictions with intervals](reports/pred_vs_actual.png)
## Project structure

```
housing/
  features.py    # domain feature engineering (sklearn transformer)
  train.py       # CV model comparison, conformal calibration, metrics, plots
  predict.py     # load bundle, predict with intervals, SHAP explanations
  whatif.py      # renovation scenario simulator
  demo_data.py   # synthetic data so the repo runs without Kaggle (not real data)
app.py           # Streamlit UI
tests/           # pytest
```

## Limitations

- Trained on one city's data (Ames, Iowa, 2006-2010). It will not transfer to other markets or today's prices.
- What-if results are **associations**, not causal estimates of renovation returns.
- Conformal guarantees assume new houses resemble the training data (exchangeability).
- Interval width is constant in log space, so it is not adapted per house.
-- The what-if simulator reflects patterns in past sales. For example, "full remodel" can show a small negative change because remodeled houses in the data tend to be older.

## Ideas to extend

Per-house adaptive intervals (conformalized quantile regression), hyperparameter search with Optuna,
Docker + deployment on Streamlit Community Cloud, monitoring for data drift.
