"""Shared feature definitions and preprocessing, used by training AND prediction."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "price"

NUMERIC = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "floors",
    "age_years",
    "garage_spaces",
    "has_pool",
    "distance_to_center_km",
    # engineered
    "total_rooms",
    "area_per_bedroom",
    "is_new",
]
ORDINAL = ["condition"]
CONDITION_ORDER = ["Poor", "Fair", "Good", "Excellent"]
NOMINAL = ["location"]

RAW_COLUMNS = [
    "area_sqft", "bedrooms", "bathrooms", "floors", "age_years", "condition",
    "garage_spaces", "has_pool", "location", "distance_to_center_km",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create engineered columns from raw ones (safe on single-row frames)."""
    df = df.copy()
    df["total_rooms"] = df["bedrooms"] + df["bathrooms"]
    df["area_per_bedroom"] = df["area_sqft"] / df["bedrooms"].clip(lower=1)
    df["is_new"] = (df["age_years"] <= 5).astype(float)
    df.loc[df["age_years"].isna(), "is_new"] = np.nan
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    ordinal_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OrdinalEncoder(
                    categories=[CONDITION_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    nominal_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, NUMERIC),
            ("ord", ordinal_pipe, ORDINAL),
            ("nom", nominal_pipe, NOMINAL),
        ]
    )
