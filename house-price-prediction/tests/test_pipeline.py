import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from predict import MODEL_PATH, predict_price  # noqa: E402

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="train the model first")

BASE = {
    "area_sqft": 1800, "bedrooms": 3, "bathrooms": 2, "floors": 1, "age_years": 10,
    "condition": "Good", "garage_spaces": 1, "has_pool": 0, "location": "Suburb",
    "distance_to_center_km": 12,
}


def test_prediction_is_positive():
    assert predict_price(BASE) > 0


def test_bigger_house_costs_more():
    assert predict_price({**BASE, "area_sqft": 3000}) > predict_price({**BASE, "area_sqft": 1200})


def test_waterfront_beats_rural():
    assert predict_price({**BASE, "location": "Waterfront"}) > predict_price({**BASE, "location": "Rural"})


def test_handles_missing_values():
    assert predict_price({**BASE, "age_years": None, "condition": None, "distance_to_center_km": None}) > 0
