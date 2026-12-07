"""Predict a house price from the command line or from Python.

Examples:
    python src/predict.py --area 2000 --bedrooms 3 --bathrooms 2 --location Suburb
    python src/predict.py --area 3200 --bedrooms 4 --bathrooms 3 --location Waterfront \
        --age 5 --condition Excellent --pool
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from features import RAW_COLUMNS, add_features

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "house_price_model.joblib"
_model = None


def load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"{MODEL_PATH} not found. Run: python src/train.py")
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_price(house: dict) -> float:
    """house: dict with keys from features.RAW_COLUMNS (missing values allowed as None)."""
    row = {c: house.get(c) for c in RAW_COLUMNS}
    X = add_features(pd.DataFrame([row]).astype(
        {"age_years": float, "distance_to_center_km": float}
    ))
    return float(load_model().predict(X)[0])


def main() -> None:
    p = argparse.ArgumentParser(description="House price prediction")
    p.add_argument("--area", type=float, required=True, help="area in sqft")
    p.add_argument("--bedrooms", type=int, required=True)
    p.add_argument("--bathrooms", type=int, required=True)
    p.add_argument("--floors", type=int, default=1)
    p.add_argument("--age", type=float, default=None, help="age in years")
    p.add_argument("--condition", choices=["Poor", "Fair", "Good", "Excellent"], default="Good")
    p.add_argument("--garage", type=int, default=1, help="garage spaces")
    p.add_argument("--pool", action="store_true")
    p.add_argument("--location", choices=["Downtown", "Suburb", "Waterfront", "Rural"],
                   default="Suburb")
    p.add_argument("--distance", type=float, default=None, help="km to city center")
    a = p.parse_args()

    price = predict_price({
        "area_sqft": a.area, "bedrooms": a.bedrooms, "bathrooms": a.bathrooms,
        "floors": a.floors, "age_years": a.age, "condition": a.condition,
        "garage_spaces": a.garage, "has_pool": int(a.pool), "location": a.location,
        "distance_to_center_km": a.distance,
    })
    print(f"Estimated price: {price:,.0f}")


if __name__ == "__main__":
    main()
