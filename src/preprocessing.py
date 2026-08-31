"""Cleaning the raw sheet into something predictable to work with."""

import re

import numpy as np
import pandas as pd

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

# The dataset is mostly tidy, but public tourism data loves old state names.
STATE_ALIASES = {
    "Orissa": "Odisha",
    "Pondicherry": "Puducherry",
    "Uttaranchal": "Uttarakhand",
    "NCT of Delhi": "Delhi",
    "Andaman and Nicobar Islands": "Andaman & Nicobar Islands",
    "Jammu and Kashmir": "Jammu & Kashmir",
    "Daman and Diu": "Daman & Diu",
}


def _clean_name(name):
    name = str(name).strip().lower()
    name = name.replace("%", "pct").replace("&", "and")
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def format_columns(df):
    """snake_case everything - 'Tourism Revenue (INR Crore)' is unusable."""
    df = df.copy()
    df.columns = [_clean_name(c) for c in df.columns]
    return df


def clean_data(df):
    """Trim, de-duplicate, fix types and patch the odd missing value."""
    df = df.copy()

    # strip stray whitespace out of every text column
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype("string").str.strip()

    if "state" in df.columns:
        df["state"] = df["state"].replace(STATE_ALIASES)
        df = df[df["state"].notna() & (df["state"] != "")]

    if "month" in df.columns:
        df["month"] = df["month"].str.capitalize()
        df = df[df["month"].isin(MONTH_ORDER)]

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric_cols = [
        c for c in df.columns
        if c not in {"state", "month", "date", "purpose_of_visit"}
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    subset = [c for c in ("state", "month") if c in df.columns]
    df = df.drop_duplicates(subset=subset or None, keep="first")
    if len(df) < before:
        print(f"Dropped {before - len(df)} duplicate rows")

    # a state that is missing one month gets the median of its own year,
    # which is a lot safer than a blanket forward fill across states
    for col in numeric_cols:
        if df[col].isna().any() and "state" in df.columns:
            df[col] = df[col].fillna(df.groupby("state")[col].transform("median"))
            df[col] = df[col].fillna(df[col].median())

    # rows without footfall are useless for us
    for col in ("domestic_tourists", "foreign_tourists"):
        if col in df.columns:
            df = df[df[col].notna()]

    sort_cols = [c for c in ("state", "month_number") if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols)

    return df.reset_index(drop=True)


def month_to_number(series):
    """'January' -> 1. Falls back to NaN for anything unexpected."""
    lookup = {name: i + 1 for i, name in enumerate(MONTH_ORDER)}
    return series.map(lambda m: lookup.get(str(m).capitalize(), np.nan))
