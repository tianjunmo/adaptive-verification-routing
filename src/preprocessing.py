"""Preprocessing utilities for the verification-routing experiment."""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES: List[str] = [
    "device_age_days",
    "signup_velocity_1h",
    "ip_reputation",
    "email_age_days",
    "country_mismatch",
    "proxy_detected",
    "typing_entropy",
    "session_depth",
    "risk_score",
]
CATEGORICAL_FEATURES: List[str] = ["segment"]
TARGET = "abuse_label"


def build_preprocessor() -> ColumnTransformer:
    """Create the feature preprocessing pipeline."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def split_data(
    df: pd.DataFrame, test_size: float = 0.30, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and labels into train and test subsets."""
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
