"""Leakage-safe tabular preprocessing."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Build an unfitted transformer; callers fit it on training rows only."""
    categorical = features.select_dtypes(exclude="number").columns.tolist()
    numerical = features.select_dtypes(include="number").columns.tolist()
    numerical_pipeline = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numerical", numerical_pipeline, numerical),
            ("categorical", categorical_pipeline, categorical),
        ],
        sparse_threshold=0,
    )
