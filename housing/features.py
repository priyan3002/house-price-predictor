"""Domain feature engineering for house-price data (Ames / Kaggle Housing Prices)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

QUALITY_MAP = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
QUALITY_COLS = ["ExterQual", "KitchenQual", "BsmtQual", "HeatingQC"]


class HouseFeatures(BaseEstimator, TransformerMixin):
    """Adds buyer-meaningful features. Stateless, so it cannot leak information
    from validation/test rows when used inside a cross-validated Pipeline."""

    def fit(self, X, y=None):
        return self

    @staticmethod
    def _num(X, col):
        if col in X:
            return pd.to_numeric(X[col], errors="coerce").fillna(0)
        return pd.Series(0.0, index=X.index)

    def transform(self, X):
        X = X.copy()
        n = lambda c: self._num(X, c)

        X["TotalSF"] = n("TotalBsmtSF") + n("1stFlrSF") + n("2ndFlrSF")
        yr_sold = n("YrSold").replace(0, np.nan)
        X["HouseAge"] = (yr_sold - n("YearBuilt")).clip(lower=0).fillna(0)
        X["RemodAge"] = (yr_sold - n("YearRemodAdd")).clip(lower=0).fillna(0)
        X["IsRemodeled"] = (n("YearRemodAdd") != n("YearBuilt")).astype(int)
        X["IsNew"] = (X["HouseAge"] <= 2).astype(int)
        X["TotalBaths"] = (n("FullBath") + 0.5 * n("HalfBath")
                           + n("BsmtFullBath") + 0.5 * n("BsmtHalfBath"))
        X["PorchSF"] = (n("WoodDeckSF") + n("OpenPorchSF") + n("EnclosedPorch")
                        + n("3SsnPorch") + n("ScreenPorch"))
        X["HasPool"] = (n("PoolArea") > 0).astype(int)
        X["HasGarage"] = (n("GarageArea") > 0).astype(int)
        X["HasFireplace"] = (n("Fireplaces") > 0).astype(int)
        X["QualxSF"] = n("OverallQual") * X["TotalSF"]

        for c in QUALITY_COLS:  # ordinal view of quality ratings
            if c in X:
                X[c + "_ord"] = X[c].map(QUALITY_MAP)

        if "MSSubClass" in X:  # a code, not a quantity
            X["MSSubClass"] = X["MSSubClass"].astype(str)
        return X
