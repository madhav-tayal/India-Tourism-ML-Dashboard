"""Extra columns the model and the dashboard both lean on."""

import numpy as np
import pandas as pd

from src.preprocessing import MONTH_ORDER, month_to_number

# Rough Indian travel calendar. Not textbook meteorology, but it matches how
# people actually plan trips.
SEASONS = {
    1: "Winter", 2: "Winter", 3: "Summer", 4: "Summer", 5: "Summer",
    6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
    10: "Post-monsoon", 11: "Post-monsoon", 12: "Winter",
}


def create_features(df):
    df = df.copy()

    # The sheet calls this "Growth % (Approx.)" and it is a year-on-year
    # figure, not a month-on-month one. Rename it before anybody confuses it
    # with the growth_rate we work out below.
    if "growth_pct_approx" in df.columns:
        df = df.rename(columns={"growth_pct_approx": "annual_growth_pct"})

    # month_num: prefer the month name, fall back to whatever the sheet had
    if "month" in df.columns:
        df["month_num"] = month_to_number(df["month"])
    if "month_num" not in df.columns or df["month_num"].isna().any():
        df["month_num"] = df.get("month_number", pd.Series(np.nan, index=df.index))
    df["month_num"] = df["month_num"].astype(int)

    df = df.sort_values(["state", "month_num"]).reset_index(drop=True)

    # the sheet ships a total already, but recompute it so the parts always add up
    df["total_tourists"] = df["domestic_tourists"] + df["foreign_tourists"]
    df["foreign_share"] = (df["foreign_tourists"] / df["total_tourists"] * 100).round(3)

    df["season"] = df["month_num"].map(SEASONS)

    grouped = df.groupby("state", sort=False)["total_tourists"]

    # Month-on-month change, in percent. Handy in the row-level table, but
    # don't average it across a state - one quiet month sends it to +600%.
    df["growth_rate"] = (grouped.pct_change() * 100).round(2)

    # The seasonality columns in the source file are worked out from revenue,
    # not footfall, so they are no use for "when is this place busy".
    # 100 = an average month for that state.
    df["footfall_index"] = (df["total_tourists"] / grouped.transform("mean") * 100).round(1)
    df["is_peak_month"] = df["footfall_index"] >= 110

    df["rolling_3m"] = (
        grouped.transform(lambda s: s.rolling(3, min_periods=1).mean()).round(0)
    )

    # how big a slice of that month's national footfall the state took
    monthly_total = df.groupby("month_num")["total_tourists"].transform("sum")
    df["national_share"] = (df["total_tourists"] / monthly_total * 100).round(3)

    if "tourism_revenue_inr_crore" in df.columns:
        # revenue is in crore, footfall in people -> rupees per head
        df["revenue_per_tourist"] = (
            df["tourism_revenue_inr_crore"] * 1e7 / df["total_tourists"]
        ).round(2)

    df["month"] = pd.Categorical(df["month"], categories=MONTH_ORDER, ordered=True)

    return df
