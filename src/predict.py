"""Loading the trained model and using it to look one year ahead.

A note on the forecast, because it is easy to oversell: there is exactly one
year of data here and the month-to-month footfall is close to noise
(lag-1 correlation is ~0.00). Fitting a trend model to that would be
theatre. So the footfall projection is a seasonal-naive one - next year
repeats this year's shape, scaled by a growth assumption you control - and
the ML model is used for the part it is actually good at, turning footfall
into a revenue estimate.
"""

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, project_path
from src.preprocessing import MONTH_ORDER

_model_cache = {}


def load_model(cfg=None):
    """Load the pickled bundle (pipeline + the feature list it was fit on)."""
    cfg = cfg or load_config()
    path = project_path(cfg["model"]["path"])

    key = str(path)
    stamp = path.stat().st_mtime if path.exists() else None
    if key in _model_cache and _model_cache[key][0] == stamp:
        return _model_cache[key][1]

    if not path.exists():
        raise FileNotFoundError(
            f"No model at {path}. Run `python main.py` first to build one."
        )

    bundle = joblib.load(path)
    if not isinstance(bundle, dict):  # older pickles were the bare pipeline
        bundle = {"pipeline": bundle, "features": None, "target": "tourism_revenue_inr_crore"}

    _model_cache[key] = (stamp, bundle)
    return bundle


def predict_revenue(frame, bundle=None, cfg=None):
    """Predicted revenue in INR crore for every row of `frame`."""
    bundle = bundle or load_model(cfg)
    features = bundle.get("features")
    X = frame[features] if features else frame
    preds = bundle["pipeline"].predict(X)
    return np.clip(preds, 0, None)


def default_growth(df, state):
    """The growth rate we suggest for a state, taken from the dataset's own
    year-on-year estimate. Falls back to 5% if that column isn't around."""
    rows = df[df["state"] == state]
    if "annual_growth_pct" in rows.columns and rows["annual_growth_pct"].notna().any():
        return float(np.clip(rows["annual_growth_pct"].mean(), -15, 25).round(2))
    return 5.0


def project_footfall(df, state, growth_pct=None, horizon=12):
    """Repeat the state's yearly shape into next year, scaled by growth.

    The growth is phased in month by month instead of applied as one jump in
    January, which keeps the line continuous where the two years meet.
    """
    history = df[df["state"] == state].sort_values("month_num")
    if history.empty:
        raise ValueError(f"No rows for state {state!r}")

    if growth_pct is None:
        growth_pct = default_growth(df, state)

    horizon = int(np.clip(horizon, 1, 24))
    rows = []
    for step in range(1, horizon + 1):
        # step 1 is next January if we have a full 12 months of history
        source = history.iloc[(step - 1) % len(history)]
        factor = (1 + growth_pct / 100) ** (step / 12)
        month_num = int(source["month_num"])

        rows.append(
            {
                "state": state,
                "month_num": month_num,
                "month": MONTH_ORDER[month_num - 1],
                "step": step,
                "domestic_tourists": float(source["domestic_tourists"]) * factor,
                "foreign_tourists": float(source["foreign_tourists"]) * factor,
                "purpose_of_visit": source.get("purpose_of_visit", "Leisure"),
            }
        )

    out = pd.DataFrame(rows)
    out["total_tourists"] = out["domestic_tourists"] + out["foreign_tourists"]
    out["foreign_share"] = out["foreign_tourists"] / out["total_tourists"] * 100
    return out


def forecast_state(df, state, growth_pct=None, horizon=12, bundle=None, cfg=None):
    """Actuals plus a projected next year, both scored by the model.

    Returns one tidy frame with a `period` column so it plots in one go.
    """
    cfg = cfg or load_config()
    bundle = bundle or load_model(cfg)

    history = df[df["state"] == state].sort_values("month_num").copy()
    history["period"] = "Actual"
    history["step"] = range(1, len(history) + 1)
    history["predicted_revenue"] = predict_revenue(history, bundle)

    future = project_footfall(df, state, growth_pct, horizon)
    future["period"] = "Projected"
    future["step"] = future["step"] + len(history)
    future["predicted_revenue"] = predict_revenue(future, bundle)

    keep = [
        "state", "period", "step", "month", "month_num",
        "domestic_tourists", "foreign_tourists", "total_tourists",
        "foreign_share", "purpose_of_visit", "predicted_revenue",
    ]
    if "tourism_revenue_inr_crore" in history.columns:
        keep.append("tourism_revenue_inr_crore")

    combined = pd.concat([history, future], ignore_index=True)
    for col in keep:
        if col not in combined.columns:
            combined[col] = np.nan

    return combined[keep].sort_values("step").reset_index(drop=True)


def predict_future(months=12, state=None, df=None, cfg=None):
    """Convenience wrapper for the command line / quick checks."""
    cfg = cfg or load_config()
    if df is None:
        df = pd.read_csv(project_path(cfg["data"]["processed_file"]))
    state = state or df.groupby("state")["total_tourists"].sum().idxmax()
    return forecast_state(df, state, horizon=months, cfg=cfg)
