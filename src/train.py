"""Trains the revenue model.

What the model does: given a state, a month, the footfall mix and the main
purpose of visit, estimate that month's tourism revenue in INR crore.

What it deliberately does NOT use: revenue_per_tourist, annual_avg_revenue,
seasonality_index/ratio and the est_*_revenue columns. Every one of those is
derived from the revenue figure itself, so feeding them in gives you a
gorgeous R2 and a model that has learnt nothing.
"""

import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config, project_path

LEAKY_COLUMNS = [
    "revenue_per_tourist",
    "revenue_per_tourist_inr",
    "annual_avg_revenue",
    "seasonality_index",
    "seasonality_ratio",
    "est_domestic_revenue_crore",
    "est_foreign_revenue_crore",
    "domestic_revenue_percent",
    "foreign_revenue_percent",
    "domestic_spend_per_person_crore",
    "foreign_spend_per_person_crore",
]


def build_pipeline(cfg):
    numeric = cfg["model"]["numeric_features"]
    categorical = cfg["model"]["categorical_features"]

    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ("num", StandardScaler(), numeric),
        ]
    )
    return Pipeline([("prep", pre), ("model", Ridge(alpha=cfg["model"]["alpha"]))])


def _scores(y_true, y_pred):
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 3),
        "mape_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 3),
    }


def split_by_month(df, holdout_months):
    """Hold back the last months of the year instead of a random split -
    a random split would let November leak into the training set."""
    cutoff = df["month_num"].max() - holdout_months
    train = df[df["month_num"] <= cutoff]
    test = df[df["month_num"] > cutoff]
    return train, test


def train_model(df, cfg=None, save=True):
    cfg = cfg or load_config()
    target = cfg["model"]["target"]
    features = cfg["model"]["categorical_features"] + cfg["model"]["numeric_features"]

    missing = [c for c in features + [target] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns needed for training: {missing}")

    data = df.dropna(subset=features + [target]).copy()
    train, test = split_by_month(data, cfg["model"]["holdout_months"])
    print(f"Training on {len(train)} rows, evaluating on {len(test)}")

    pipe = build_pipeline(cfg)
    pipe.fit(train[features], train[target])
    preds = pipe.predict(test[features])

    metrics = {"holdout": _scores(test[target], preds)}

    # sanity check: is the model beating "just use this state's average"?
    state_avg = train.groupby("state")[target].mean()
    baseline = test["state"].map(state_avg).fillna(train[target].mean())
    metrics["baseline_state_average"] = _scores(test[target], baseline)

    cv = cross_val_score(
        build_pipeline(cfg),
        data[features],
        data[target],
        cv=KFold(5, shuffle=True, random_state=cfg["model"]["random_state"]),
        scoring="r2",
    )
    metrics["cv_r2_mean"] = round(float(np.mean(cv)), 3)
    metrics["cv_r2_std"] = round(float(np.std(cv)), 3)

    print(
        "Holdout  -> R2 {r2}  MAE {mae} Cr  MAPE {mape_pct}%".format(**metrics["holdout"])
    )
    print(
        "Baseline -> R2 {r2}  MAE {mae} Cr  MAPE {mape_pct}%".format(
            **metrics["baseline_state_average"]
        )
    )

    # the model that gets shipped sees the whole year
    final = build_pipeline(cfg)
    final.fit(data[features], data[target])

    if save:
        import joblib

        model_path = project_path(cfg["model"]["path"])
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": final, "features": features, "target": target}, model_path)

        report = {
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "model": "Ridge regression (one-hot state & purpose, scaled numerics)",
            "target": target,
            "features": features,
            "rows": {"total": len(data), "train": len(train), "holdout": len(test)},
            "metrics": metrics,
            "excluded_as_leakage": [c for c in LEAKY_COLUMNS if c in df.columns],
        }
        metrics_path = project_path(cfg["model"]["metrics_path"])
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print(f"Model saved to {model_path.name}, metrics to {metrics_path.name}")

    return final, metrics
