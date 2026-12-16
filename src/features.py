"""Shared cleaning and feature engineering utilities used by notebook and Streamlit app."""

from __future__ import annotations

import numpy as np
import pandas as pd


def clean_raw_dataframe(df: pd.DataFrame, target_col: str | None = "Exam_Score") -> pd.DataFrame:
    """Standardize text columns, remove exact duplicates, and handle out-of-bounds values."""
    cleaned = df.copy()

    # Strip whitespace and standardize title casing while keeping missing values as np.nan
    text_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        series = (
            cleaned[col]
            .astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.title()
        )
        cleaned[col] = series.astype(object).where(series.notna(), np.nan)

    bounds = {
        "Study_Hours": (0.5, 14.0),
        "Attendance_Pct": (0.0, 100.0),
        "Previous_Score": (0.0, 100.0),
        "Sleep_Hours": (3.0, 12.0),
        "Practice_Papers": (0.0, 30.0),
    }

    if target_col and target_col in cleaned.columns:
        # Training/EDA mode: remove exact duplicates and corrupted out-of-range records
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        for col, (low, high) in bounds.items():
            if col in cleaned.columns:
                cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
                valid_mask = cleaned[col].isna() | ((cleaned[col] >= low) & (cleaned[col] <= high))
                cleaned = cleaned[valid_mask]

        cleaned[target_col] = pd.to_numeric(cleaned[target_col], errors="coerce")
        cleaned = cleaned.dropna(subset=[target_col])
        cleaned = cleaned[(cleaned[target_col] >= 0.0) & (cleaned[target_col] <= 100.0)]
        cleaned = cleaned.reset_index(drop=True)
    else:
        # Inference mode: coerce types and clamp inputs to valid domain ranges
        for col, (low, high) in bounds.items():
            if col in cleaned.columns:
                cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").clip(lower=low, upper=high)

    return cleaned


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create non-collinear domain features dynamically when source columns exist."""
    engineered = df.copy()

    if {"Study_Hours", "Attendance_Pct"}.issubset(engineered.columns):
        engineered["Effective_Study_Index"] = (
            engineered["Study_Hours"] * (engineered["Attendance_Pct"] / 100.0)
        ).round(3)

    if {"Practice_Papers", "Study_Hours"}.issubset(engineered.columns):
        engineered["Practice_Intensity"] = (
            engineered["Practice_Papers"] / (engineered["Study_Hours"] + 1.0)
        ).round(3)

    if "Sleep_Hours" in engineered.columns:
        engineered["Optimal_Sleep_Flag"] = (
            engineered["Sleep_Hours"].between(6.5, 8.5).astype(float)
        )

    return engineered
