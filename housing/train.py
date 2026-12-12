"""Train, compare models with cross-validation, and calibrate prediction intervals.

Usage:  python -m housing.train --data data/train.csv --out models/model.joblib
"""
import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from housing.features import HouseFeatures

TARGET = "SalePrice"


def build_pipeline(model):
    """features -> preprocessing -> model, so every step is fit on training folds only."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    pre = ColumnTransformer(
        [("num", num, make_column_selector(dtype_include=np.number)),
         ("cat", cat, make_column_selector(dtype_exclude=np.number))],
        sparse_threshold=0)
    return Pipeline([("features", HouseFeatures()), ("pre", pre), ("model", model)])


def candidates(quick=False):
    n = 60 if quick else 600
    return {
        "ridge": Ridge(alpha=10),
        "random_forest": RandomForestRegressor(n_estimators=n // 2, n_jobs=-1, random_state=0),
        "xgboost": XGBRegressor(n_estimators=n, learning_rate=0.03, max_depth=4, subsample=0.8,
                                colsample_bytree=0.6, random_state=0, n_jobs=-1),
    }


def conformal_quantile(abs_residuals, alpha=0.1):
    """Split-conformal: the (1-alpha) quantile with finite-sample correction.
    Gives intervals with >= (1-alpha) coverage on exchangeable new data, no distribution assumptions."""
    r = np.sort(np.asarray(abs_residuals))
    k = math.ceil((len(r) + 1) * (1 - alpha))
    return float(r[min(k, len(r)) - 1])


def train(data_path, out_path, alpha=0.1, quick=False, seed=0):
    df = pd.read_csv(data_path)
    df = df.drop(columns=["Id"], errors="ignore").dropna(subset=[TARGET])
    X, y = df.drop(columns=[TARGET]), np.log1p(df[TARGET])  # model log-price: errors become percentages

    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.15, random_state=seed)
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_rest, y_rest, test_size=0.2, random_state=seed)

    # 1) compare models with 5-fold CV on the fitting data only
    cv = {}
    for name, m in candidates(quick).items():
        s = cross_val_score(build_pipeline(m), X_fit, y_fit, cv=5,
                            scoring="neg_root_mean_squared_error")
        cv[name] = float(-s.mean())
        print(f"{name:14s} CV RMSE (log price): {cv[name]:.4f}")
    best = min(cv, key=cv.get)
    print(f"Best model: {best}")

    # 2) refit best, calibrate interval width on a separate calibration set
    pipe = build_pipeline(candidates(quick)[best]).fit(X_fit, y_fit)
    q = conformal_quantile(np.abs(y_cal - pipe.predict(X_cal)), alpha)

    # 3) honest evaluation on untouched test set
    pred = pipe.predict(X_test)
    lo, hi = pred - q, pred + q
    metrics = {
        "best_model": best, "cv_rmse_log": cv,
        "test_rmse_log": float(np.sqrt(np.mean((y_test - pred) ** 2))),
        "test_mae_dollars": float(mean_absolute_error(np.expm1(y_test), np.expm1(pred))),
        "test_r2": float(r2_score(y_test, pred)),
        "interval_target_coverage": 1 - alpha,
        "interval_test_coverage": float(np.mean((y_test >= lo) & (y_test <= hi))),
        "interval_half_width_pct": float(np.expm1(q) * 100),
        "n_train": len(X_fit), "n_calibration": len(X_cal), "n_test": len(X_test),
    }

    num_cols = X.select_dtypes(include=np.number).columns
    defaults = {c: (X[c].median() if c in num_cols else X[c].mode().iloc[0]) for c in X.columns}
    bundle = {"model": pipe, "q": q, "alpha": alpha, "defaults": defaults,
              "columns": list(X.columns), "metrics": metrics,
              "background": X_fit.sample(min(100, len(X_fit)), random_state=seed)}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(metrics, indent=2))
    _plot(y_test, pred, lo, hi)
    print(json.dumps({k: v for k, v in metrics.items() if k != "cv_rmse_log"}, indent=2))
    return bundle


def _plot(y_true, pred, lo, hi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, p = np.expm1(np.asarray(y_true)), np.expm1(pred)
    order = np.argsort(t)[:: max(1, len(t) // 60)]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.errorbar(t[order], p[order], yerr=[(p - np.expm1(lo))[order], (np.expm1(hi) - p)[order]],
                fmt="o", ms=3, alpha=.6, elinewidth=.8)
    lim = [min(t.min(), p.min()), max(t.max(), p.max())]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set(xlabel="Actual price ($)", ylabel="Predicted price ($)", title="Predictions with 90% conformal intervals")
    fig.tight_layout()
    fig.savefig("reports/pred_vs_actual.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train.csv")
    ap.add_argument("--out", default="models/model.joblib")
    ap.add_argument("--alpha", type=float, default=0.1, help="1 - interval coverage")
    ap.add_argument("--quick", action="store_true", help="smaller models, for fast runs")
    a = ap.parse_args()
    train(a.data, a.out, a.alpha, a.quick)
