import numpy as np
import pandas as pd
import pytest

from housing.demo_data import make_demo_data
from housing.features import HouseFeatures
from housing.predict import make_row, predict
from housing.train import conformal_quantile, train


def test_features_added_and_robust_to_missing_columns():
    out = HouseFeatures().transform(pd.DataFrame({"1stFlrSF": [1000], "2ndFlrSF": [500]}))
    assert out["TotalSF"].iloc[0] == 1500
    assert out["HouseAge"].iloc[0] == 0  # no year info -> safe default


def test_house_age_never_negative():
    df = pd.DataFrame({"YearBuilt": [2010], "YrSold": [2008]})
    assert HouseFeatures().transform(df)["HouseAge"].iloc[0] == 0


def test_conformal_quantile_coverage():
    rng = np.random.default_rng(0)
    cal, test = np.abs(rng.normal(size=2000)), np.abs(rng.normal(size=20000))
    q = conformal_quantile(cal, alpha=0.1)
    assert 0.88 < np.mean(test <= q) < 0.92


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    d = tmp_path_factory.mktemp("d")
    make_demo_data(600).to_csv(d / "train.csv", index=False)
    import os
    os.chdir(d)  # train() writes reports/ relative to cwd
    return train(d / "train.csv", d / "model.joblib", quick=True)


def test_end_to_end(bundle):
    assert bundle["metrics"]["test_r2"] > 0.7
    assert bundle["metrics"]["interval_test_coverage"] > 0.75
    row = make_row(bundle, OverallQual=8)
    r = predict(bundle, row).iloc[0]
    assert r.low < r.price < r.high


def test_better_quality_costs_more(bundle):
    lo = predict(bundle, make_row(bundle, OverallQual=4)).price.iloc[0]
    hi = predict(bundle, make_row(bundle, OverallQual=9)).price.iloc[0]
    assert hi > lo
