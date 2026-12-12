"""Renovation what-if simulator: how much does the model value a change to this house?

Caveat: these are statistical associations learned from past sales, not guaranteed
causal returns. Use as a rough guide, not as renovation advice."""
import pandas as pd
from housing.predict import predict


def _quality(r):
    r["OverallQual"] = min(10, r["OverallQual"] + 1)


def _bath(r):
    r["FullBath"] = r["FullBath"] + 1


def _garage(r):
    r["GarageCars"] = max(2, r["GarageCars"])
    r["GarageArea"] = max(500, r["GarageArea"])


def _remodel(r):
    r["YearRemodAdd"] = r["YrSold"]


def _addition(r):
    r["GrLivArea"] += 200
    r["1stFlrSF"] += 200


SCENARIOS = {
    "Raise overall quality by 1 point": _quality,
    "Add a full bathroom": _bath,
    "Build a 2-car garage": _garage,
    "Full remodel (renovated this year)": _remodel,
    "Add 200 sq ft of living space": _addition,
}


def run_whatif(bundle, row):
    base = predict(bundle, row)["price"].iloc[0]
    out = []
    for name, fn in SCENARIOS.items():
        r = row.copy()
        rr = r.iloc[0].copy()
        fn(rr)
        new = predict(bundle, rr.to_frame().T.astype(row.dtypes.to_dict()))["price"].iloc[0]
        out.append({"scenario": name, "new_price": new, "change_$": new - base,
                    "change_%": (new / base - 1) * 100})
    return pd.DataFrame(out).sort_values("change_$", ascending=False)
