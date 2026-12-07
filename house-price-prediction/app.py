"""Streamlit web app.  Run:  streamlit run app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from predict import predict_price  # noqa: E402

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 House Price Predictor")
st.caption("Enter the property details to get an estimated price.")

c1, c2 = st.columns(2)
with c1:
    area = st.number_input("Area (sqft)", 450, 6000, 1800, step=50)
    bedrooms = st.slider("Bedrooms", 1, 7, 3)
    bathrooms = st.slider("Bathrooms", 1, 6, 2)
    floors = st.selectbox("Floors", [1, 2, 3])
    garage = st.selectbox("Garage spaces", [0, 1, 2], index=1)
with c2:
    location = st.selectbox("Location", ["Downtown", "Suburb", "Waterfront", "Rural"], index=1)
    condition = st.select_slider("Condition", ["Poor", "Fair", "Good", "Excellent"], value="Good")
    age = st.number_input("Age (years)", 0, 100, 15)
    distance = st.number_input("Distance to center (km)", 0.0, 100.0, 10.0, step=0.5)
    pool = st.checkbox("Swimming pool")

if st.button("Predict price", type="primary"):
    try:
        price = predict_price({
            "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
            "floors": floors, "age_years": age, "condition": condition,
            "garage_spaces": garage, "has_pool": int(pool), "location": location,
            "distance_to_center_km": distance,
        })
        st.success(f"Estimated price: **{price:,.0f}**")
        st.caption("Typical error is about ±8% on this dataset.")
    except FileNotFoundError as e:
        st.error(str(e))
