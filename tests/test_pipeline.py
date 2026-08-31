"""Checks for the things that actually went wrong while building this.

Run with:  pytest -q
"""

import numpy as np
import pandas as pd
import pytest

from dashboard import query
from src.config import load_config, project_path
from src.feature_engg import create_features
from src.predict import project_footfall
from src.preprocessing import clean_data, format_columns, month_to_number
from src.train import LEAKY_COLUMNS, split_by_month

CFG = load_config()


@pytest.fixture(scope="module")
def raw():
    path = project_path(CFG["data"]["raw_dir"]) / CFG["data"]["source_file"]
    if not path.exists():
        pytest.skip("raw dataset not available")
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def processed():
    path = project_path(CFG["data"]["processed_file"])
    if not path.exists():
        pytest.skip("run `python main.py` first")
    return pd.read_csv(path)


def test_column_names_get_flattened():
    df = pd.DataFrame({"Tourism Revenue (INR Crore)": [1], "Growth % (Approx.)": [2]})
    assert list(format_columns(df).columns) == [
        "tourism_revenue_inr_crore",
        "growth_pct_approx",
    ]


def test_month_names_map_to_numbers():
    months = pd.Series(["January", "december", "Nonsense"])
    assert list(month_to_number(months))[:2] == [1, 12]
    assert np.isnan(list(month_to_number(months))[2])


def test_clean_data_drops_repeated_state_months():
    df = pd.DataFrame(
        {
            "state": ["Goa", "Goa", "Kerala"],
            "month": ["January", "January", "January"],
            "month_number": [1, 1, 1],
            "domestic_tourists": [10, 10, 20],
            "foreign_tourists": [1, 1, 2],
        }
    )
    assert len(clean_data(df)) == 2


def test_old_state_names_are_renamed():
    df = pd.DataFrame(
        {
            "state": ["Orissa"],
            "month": ["March"],
            "domestic_tourists": [1],
            "foreign_tourists": [1],
        }
    )
    assert clean_data(df)["state"].iloc[0] == "Odisha"


def test_features_are_internally_consistent(processed):
    parts = processed["domestic_tourists"] + processed["foreign_tourists"]
    assert np.allclose(parts, processed["total_tourists"])
    # every state should average out to an index of 100 across its own year
    per_state = processed.groupby("state")["footfall_index"].mean()
    assert np.allclose(per_state, 100, atol=1.0)


def test_first_month_has_no_growth_rate(processed):
    first = processed.sort_values("month_num").groupby("state").head(1)
    assert first["growth_rate"].isna().all()


def test_pipeline_end_to_end_on_the_raw_file(raw):
    df = create_features(clean_data(format_columns(raw)))
    assert len(df) == len(raw)
    assert df["month_num"].between(1, 12).all()
    assert not df["total_tourists"].isna().any()


def test_holdout_split_takes_the_end_of_the_year(processed):
    train, test = split_by_month(processed, CFG["model"]["holdout_months"])
    assert train["month_num"].max() < test["month_num"].min()
    assert len(train) + len(test) == len(processed)


def test_no_revenue_derived_column_sneaks_into_the_features():
    features = CFG["model"]["numeric_features"] + CFG["model"]["categorical_features"]
    assert not set(features) & set(LEAKY_COLUMNS)


def test_projection_follows_the_growth_assumption(processed):
    flat = project_footfall(processed, "Goa", growth_pct=0, horizon=12)
    grown = project_footfall(processed, "Goa", growth_pct=10, horizon=12)
    assert len(flat) == 12
    assert grown["total_tourists"].sum() > flat["total_tourists"].sum()
    # a 10% annual assumption should not turn into 10% a month
    assert grown["total_tourists"].sum() / flat["total_tourists"].sum() < 1.11


def test_query_box_understands_a_ranking(processed):
    result = query.answer("top 3 states by revenue", processed)
    assert result["table"] is not None
    assert len(result["table"]) == 3


def test_query_box_finds_a_state(processed):
    result = query.answer("best month to visit Kerala", processed)
    assert "Kerala" in result["text"]


def test_query_box_admits_when_it_has_nothing(processed):
    result = query.answer("", processed)
    assert result["table"] is None
