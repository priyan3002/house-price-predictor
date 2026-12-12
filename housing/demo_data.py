"""Synthetic Ames-like data so the repo runs end-to-end without the Kaggle download.
NOT real data: use the Kaggle files for real results."""
import argparse
import numpy as np
import pandas as pd

NEIGHBORHOODS = {"NridgHt": 1.35, "StoneBr": 1.3, "NoRidge": 1.3, "CollgCr": 1.05, "Somerst": 1.1,
                 "NAmes": 0.9, "Edwards": 0.85, "OldTown": 0.8, "Sawyer": 0.85, "BrkSide": 0.8}
QUAL = ["Po", "Fa", "TA", "Gd", "Ex"]


def make_demo_data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    nb = rng.choice(list(NEIGHBORHOODS), n)
    qual = np.clip(rng.normal(6, 1.4, n).round(), 1, 10).astype(int)
    yb = rng.integers(1925, 2009, n)
    sf1 = rng.normal(1100, 300, n).clip(400, 2500).round()
    sf2 = np.where(rng.random(n) < 0.4, rng.normal(600, 200, n).clip(100, 1200), 0).round()
    bsmt = rng.normal(900, 350, n).clip(0, 2400).round()
    full = np.clip(1 + (sf2 > 0) + (rng.random(n) < 0.3), 1, 3)
    garage = rng.choice([0, 1, 2, 3], n, p=[.05, .25, .6, .1])
    yr_sold = rng.integers(2006, 2011, n)
    remod = np.maximum(yb, rng.integers(1950, 2010, n) * (rng.random(n) < 0.5))
    remod = np.where(remod == 0, yb, remod)
    area = sf1 + sf2
    price = (np.exp(12.0) * (area / 1500) ** 0.7 * (1 + .09 * (qual - 6))
             * np.array([NEIGHBORHOODS[x] for x in nb]) * (1 + .004 * (yb - 1970))
             * (1 + .04 * garage) * (1 + .03 * (full - 1)) * (1 + .00005 * bsmt)
             * np.exp(rng.normal(0, .1, n)))
    df = pd.DataFrame({
        "Id": np.arange(1, n + 1), "MSSubClass": rng.choice([20, 60, 50, 120], n),
        "MSZoning": "RL", "LotFrontage": np.where(rng.random(n) < .17, np.nan, rng.normal(70, 20, n).clip(21, 200).round()),
        "LotArea": rng.normal(10000, 3500, n).clip(2000, 40000).round(), "Neighborhood": nb,
        "OverallQual": qual, "OverallCond": rng.integers(3, 9, n), "YearBuilt": yb,
        "YearRemodAdd": remod, "TotalBsmtSF": bsmt, "1stFlrSF": sf1, "2ndFlrSF": sf2,
        "GrLivArea": area, "FullBath": full, "HalfBath": rng.integers(0, 2, n),
        "BsmtFullBath": rng.integers(0, 2, n), "BsmtHalfBath": 0, "BedroomAbvGr": rng.integers(2, 5, n),
        "KitchenQual": np.array(QUAL)[np.clip(qual // 2 - 1, 0, 4)],
        "ExterQual": np.array(QUAL)[np.clip(qual // 2 - 1, 0, 4)],
        "Fireplaces": rng.choice([0, 1, 2], n, p=[.5, .4, .1]), "GarageCars": garage,
        "GarageArea": garage * 250 + rng.integers(0, 60, n) * (garage > 0),
        "PoolArea": np.where(rng.random(n) < .01, 400, 0), "WoodDeckSF": rng.integers(0, 300, n),
        "OpenPorchSF": rng.integers(0, 150, n), "YrSold": yr_sold,
    })
    df["SalePrice"] = price.round(-2).astype(int)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/train.csv")
    ap.add_argument("--n", type=int, default=1500)
    a = ap.parse_args()
    make_demo_data(a.n).to_csv(a.out, index=False)
    print(f"Wrote synthetic demo data to {a.out}")
