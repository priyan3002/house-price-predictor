"""Load a trained bundle, predict with intervals, and explain predictions with SHAP."""
import joblib
import numpy as np
import pandas as pd


def load(path="models/model.joblib"):
    return joblib.load(path)


def make_row(bundle, **overrides):
    """One-row DataFrame: training-set typical values, overridden by what the user knows."""
    row = dict(bundle["defaults"])
    row.update(overrides)
    return pd.DataFrame([row])[bundle["columns"]]


def predict(bundle, rows):
    """Returns price plus a distribution-free interval. Interval is multiplicative
    because the model works in log-price."""
    p = bundle["model"].predict(rows)
    q = bundle["q"]
    return pd.DataFrame({"price": np.expm1(p), "low": np.expm1(p - q), "high": np.expm1(p + q)},
                        index=rows.index)


def explain(bundle, row, top=8):
    """Top drivers of one prediction as % effect on price (SHAP values in log space)."""
    import shap
    pipe = bundle["model"]
    transform = lambda d: pipe[:-1].transform(d)
    names = pipe["pre"].get_feature_names_out()
    bg = transform(bundle["background"])
    explainer = shap.Explainer(pipe[-1], bg, feature_names=list(names))
    sv = explainer(transform(row))
    vals = sv.values[0]
    order = np.argsort(-np.abs(vals))[:top]
    return pd.DataFrame({
        "feature": [str(names[i]).split("__", 1)[-1] for i in order],
        "effect_pct": [float(np.expm1(vals[i]) * 100) for i in order],
    })
