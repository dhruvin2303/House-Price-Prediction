"""Generate a realistic synthetic housing dataset.

The data has built-in structure (location, size, age, condition, amenities)
plus the messiness of real data: missing values, duplicates and outliers.

To use a real dataset instead (e.g. Kaggle "House Prices" or "Housing Prices
Dataset"), drop a CSV in data/ and adjust the column lists in src/features.py.

Run:  python src/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "housing.csv"

LOCATION_MULT = {"Downtown": 1.35, "Suburb": 1.00, "Waterfront": 1.75, "Rural": 0.70}
CONDITION_MULT = {"Poor": 0.82, "Fair": 0.92, "Good": 1.00, "Excellent": 1.12}


def generate(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    location = rng.choice(
        list(LOCATION_MULT), size=n, p=[0.25, 0.40, 0.10, 0.25]
    )
    area = np.clip(rng.normal(1800, 650, n), 450, 6000).round()
    bedrooms = np.clip((area / 650 + rng.normal(0, 0.7, n)).round(), 1, 7).astype(int)
    bathrooms = np.clip((bedrooms * 0.7 + rng.normal(0, 0.6, n)).round(), 1, 6).astype(int)
    floors = rng.choice([1, 2, 3], size=n, p=[0.50, 0.38, 0.12])
    age = rng.integers(0, 60, n)
    condition = rng.choice(
        list(CONDITION_MULT), size=n, p=[0.08, 0.27, 0.45, 0.20]
    )
    garage = rng.choice([0, 1, 2], size=n, p=[0.20, 0.50, 0.30])
    has_pool = (rng.random(n) < 0.08).astype(int)

    dist = np.where(
        location == "Rural",
        rng.uniform(15, 60, n),
        np.where(location == "Suburb", rng.uniform(6, 25, n), rng.uniform(0.5, 10, n)),
    ).round(1)

    loc_mult = np.array([LOCATION_MULT[x] for x in location])
    cond_mult = np.array([CONDITION_MULT[x] for x in condition])
    age_mult = np.clip(1 - 0.006 * age, 0.65, 1.0)

    price = (
        area * 150 * loc_mult * cond_mult * age_mult
        + bedrooms * 4_000
        + bathrooms * 7_000
        + floors * 5_000
        + garage * 9_000
        + has_pool * 25_000
        - dist * 1_200
    )
    price = price * rng.lognormal(0, 0.07, n)  # market noise
    price = price.round(-2)

    df = pd.DataFrame(
        {
            "area_sqft": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "floors": floors,
            "age_years": age.astype(float),
            "condition": condition,
            "garage_spaces": garage,
            "has_pool": has_pool,
            "location": location,
            "distance_to_center_km": dist,
            "price": price,
        }
    )

    # ---- real-world messiness ----
    for col, frac in [("age_years", 0.03), ("condition", 0.02), ("distance_to_center_km", 0.02)]:
        idx = rng.choice(n, int(n * frac), replace=False)
        df.loc[idx, col] = np.nan

    out_idx = rng.choice(n, 15, replace=False)  # a few absurd listings
    df.loc[out_idx, "price"] = df.loc[out_idx, "price"] * rng.uniform(4, 8, 15)

    dupes = df.sample(int(n * 0.01), random_state=seed)
    df = pd.concat([df, dupes], ignore_index=True)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = generate()
    data.to_csv(OUT, index=False)
    print(f"Saved {len(data):,} rows to {OUT}")
