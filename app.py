"""Streamlit app: price estimate + confidence range + 'why' + renovation what-if.
Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from housing.predict import explain, load, make_row, predict
from housing.whatif import run_whatif

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")
st.title("🏠 House Price Predictor")
st.caption("Gradient-boosted / linear model on log-price with calibrated 90% prediction intervals, "
           "SHAP explanations and a renovation what-if simulator.")


@st.cache_resource
def get_bundle():
    return load("models/model.joblib")


try:
    bundle = get_bundle()
except FileNotFoundError:
    st.error("No trained model found. Run `python -m housing.train` first (see README).")
    st.stop()

d = bundle["defaults"]
neighborhoods = sorted(bundle["background"]["Neighborhood"].unique()) if "Neighborhood" in bundle["background"] else []

with st.sidebar:
    st.header("Describe the house")
    nb = st.selectbox("Neighborhood", neighborhoods, index=0) if neighborhoods else None
    qual = st.slider("Overall quality (1-10)", 1, 10, int(d["OverallQual"]))
    year = st.slider("Year built", 1880, 2010, int(d["YearBuilt"]))
    first = st.number_input("1st floor sq ft", 300, 4000, int(d["1stFlrSF"]), 50)
    second = st.number_input("2nd floor sq ft", 0, 3000, int(d["2ndFlrSF"]), 50)
    bsmt = st.number_input("Basement sq ft", 0, 4000, int(d["TotalBsmtSF"]), 50)
    lot = st.number_input("Lot area sq ft", 1000, 60000, int(d["LotArea"]), 500)
    baths = st.slider("Full bathrooms", 0, 4, int(d["FullBath"]))
    beds = st.slider("Bedrooms above ground", 0, 8, int(d["BedroomAbvGr"]))
    cars = st.slider("Garage capacity (cars)", 0, 4, int(d["GarageCars"]))

over = {"OverallQual": qual, "YearBuilt": year, "1stFlrSF": first, "2ndFlrSF": second,
        "GrLivArea": first + second, "TotalBsmtSF": bsmt, "LotArea": lot, "FullBath": baths,
        "BedroomAbvGr": beds, "GarageCars": cars, "GarageArea": cars * 250}
if nb:
    over["Neighborhood"] = nb
row = make_row(bundle, **over)
res = predict(bundle, row).iloc[0]

c1, c2, c3 = st.columns(3)
c1.metric("Estimated price", f"${res.price:,.0f}")
c2.metric("90% range (low)", f"${res.low:,.0f}")
c3.metric("90% range (high)", f"${res.high:,.0f}")
st.caption("The range is a conformal interval: on past data it contained the true price about 90% of the time.")

left, right = st.columns(2)
with left:
    st.subheader("Why this price?")
    try:
        ex = explain(bundle, row).set_index("feature")
        st.bar_chart(ex["effect_pct"])
        st.caption("Effect of each feature on price vs. a typical house (%), via SHAP.")
    except Exception as e:  # keep the app usable if SHAP fails
        st.info(f"Explanation unavailable: {e}")
with right:
    st.subheader("Renovation what-if")
    wf = run_whatif(bundle, row)
    st.dataframe(wf.style.format({"new_price": "${:,.0f}", "change_$": "${:+,.0f}", "change_%": "{:+.1f}%"}),
                 hide_index=True, width="stretch")
    st.caption("Statistical associations from past sales, not guaranteed returns.")

with st.expander("Model performance (held-out test set)"):
    m = bundle["metrics"]
    st.write(f"Best model: **{m['best_model']}** | R²: {m['test_r2']:.3f} | "
             f"MAE: ${m['test_mae_dollars']:,.0f} | interval coverage: {m['interval_test_coverage']:.1%}")
