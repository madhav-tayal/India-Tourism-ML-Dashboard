"""The little question box on the Ask tab.

This is not an LLM and does not pretend to be one. It is a pile of keyword
rules that covers the handful of questions people actually type at a tourism
dashboard: top N, best month, compare two states, how much did X make.
Anything it cannot place, it says so instead of guessing.
"""

import re

from src.preprocessing import MONTH_ORDER

# short forms people type instead of the full state name
NICKNAMES = {
    "up": "Uttar Pradesh",
    "mp": "Madhya Pradesh",
    "hp": "Himachal Pradesh",
    "tn": "Tamil Nadu",
    "ap": "Andhra Pradesh",
    "wb": "West Bengal",
    "jk": "Jammu & Kashmir",
    "j&k": "Jammu & Kashmir",
    "kashmir": "Jammu & Kashmir",
    "andaman": "Andaman & Nicobar Islands",
    "andamans": "Andaman & Nicobar Islands",
    "pondicherry": "Puducherry",
    "orissa": "Odisha",
    "delhi ncr": "Delhi",
}

# metric keyword -> (column, how to aggregate, label, unit suffix)
METRICS = {
    "revenue": ("tourism_revenue_inr_crore", "sum", "revenue", " Cr"),
    "earning": ("tourism_revenue_inr_crore", "sum", "revenue", " Cr"),
    "money": ("tourism_revenue_inr_crore", "sum", "revenue", " Cr"),
    "income": ("tourism_revenue_inr_crore", "sum", "revenue", " Cr"),
    "foreign": ("foreign_tourists", "sum", "foreign visitors", ""),
    "international": ("foreign_tourists", "sum", "foreign visitors", ""),
    "domestic": ("domestic_tourists", "sum", "domestic visitors", ""),
    "growth": ("annual_growth_pct", "mean", "year on year growth", "%"),
    "spend": ("revenue_per_tourist", "mean", "spend per visitor", " Rs"),
}

DEFAULT_METRIC = ("total_tourists", "sum", "visitors", "")

# words that mean "rank the states for me"
RANK_WORDS = ("top", "bottom", "best", "worst", "biggest", "largest", "highest",
              "lowest", "least", "fewest", "most", "rank", "leading", "busiest")

# words that mean "tell me about the calendar"
SEASON_WORDS = ("best month", "busiest month", "quietest", "peak season",
                "peak", "season", "time to visit", "time to go", "off season")

EXAMPLES = [
    "top 5 states by revenue",
    "best month to visit Kerala",
    "compare Goa and Rajasthan",
    "how many foreign tourists went to Delhi",
    "which state is busiest in December",
    "bottom 5 states",
]


def _norm(text):
    return re.sub(r"[^a-z0-9&\s]", " ", str(text).lower()).strip()


def find_states(text, known_states):
    """Every state mentioned in the question, in the order they appear."""
    lowered = _norm(text)
    hits = []

    for state in known_states:
        needle = _norm(state)
        pos = lowered.find(needle)
        # also try the first word on its own ("kerala", "goa", "sikkim")
        if pos < 0:
            first = needle.split()[0]
            if len(first) > 4:
                pos = lowered.find(first)
        if pos >= 0:
            hits.append((pos, state))

    for short, full in NICKNAMES.items():
        if full in known_states and re.search(rf"\b{re.escape(short)}\b", lowered):
            pos = lowered.find(short)
            if full not in [s for _, s in hits]:
                hits.append((pos, full))

    hits.sort()
    return [state for _, state in hits]


def find_month(text):
    lowered = _norm(text)
    for i, name in enumerate(MONTH_ORDER, start=1):
        if name.lower() in lowered or re.search(rf"\b{name[:3].lower()}\b", lowered):
            return i, name
    return None, None


def find_metric(text):
    """The metric asked for, or None if the question never named one."""
    lowered = _norm(text)
    for word, spec in METRICS.items():
        if word in lowered:
            return spec
    if any(word in lowered for word in ("tourist", "visitor", "footfall", "people")):
        return DEFAULT_METRIC
    return None


def find_count(text, fallback=5):
    match = re.search(r"\b(\d{1,2})\b", text)
    if match:
        return max(1, min(int(match.group(1)), 25))
    return fallback


def _rank(df, column, how, ascending=False):
    grouped = df.groupby("state")[column]
    series = grouped.sum() if how == "sum" else grouped.mean()
    return series.sort_values(ascending=ascending)


def _fmt(value, unit):
    if unit == "%":
        return f"{value:.2f}%"
    if unit == " Cr":
        return f"Rs {value:,.0f} Cr"
    if unit == " Rs":
        return f"Rs {value:,.0f}"
    return f"{value:,.0f}"


# nobody wants to read `tourism_revenue_inr_crore` in a results table
PRETTY = {
    "rank": "#",
    "state": "State",
    "month": "Month",
    "visitors": "Visitors",
    "total_tourists": "Visitors",
    "foreign_tourists": "Foreign visitors",
    "revenue_cr": "Revenue (Rs Cr)",
    "tourism_revenue_inr_crore": "Revenue (Rs Cr)",
    "foreign_share_pct": "Foreign %",
    "footfall_index": "Footfall index",
    "busiest_month": "Busiest month",
}


def _tidy(table):
    return table.rename(columns=lambda c: PRETTY.get(c, str(c).capitalize()))


def answer(question, df):
    """Returns {'text': ..., 'table': DataFrame or None, 'note': str or None}."""
    if not question or not question.strip():
        return {"text": "Ask me something about the states in view.", "table": None, "note": None}

    text = question.strip()
    lowered = _norm(text)
    states = sorted(df["state"].unique())
    mentioned = find_states(text, states)
    metric = find_metric(text)
    column, how, label, unit = metric or DEFAULT_METRIC
    month_num, month_name = find_month(text)
    wants_ranking = any(word in lowered for word in RANK_WORDS)

    if any(word in lowered for word in ("help", "what can you", "examples")):
        return {
            "text": "Here is roughly what I understand:",
            "table": None,
            "note": " | ".join(EXAMPLES),
        }

    # nothing in the question to hold on to - say so rather than answering
    # something the person never asked
    if not (mentioned or month_num or metric or wants_ranking):
        return {
            "text": "I could not work out what that is asking.",
            "table": None,
            "note": "Try one of these: " + " | ".join(EXAMPLES[:3]),
        }

    # --- compare two states -------------------------------------------------
    if len(mentioned) >= 2 and ("compare" in lowered or " vs " in f" {lowered} " or "versus" in lowered):
        picked = mentioned[:2]
        subset = df[df["state"].isin(picked)]
        table = (
            subset.groupby("state")
            .agg(
                visitors=("total_tourists", "sum"),
                revenue_cr=("tourism_revenue_inr_crore", "sum"),
                foreign_share_pct=("foreign_share", "mean"),
                busiest_month=("total_tourists", lambda s: subset.loc[s.idxmax(), "month"]),
            )
            .round(2)
            .reset_index()
        )
        winner = table.loc[table["visitors"].idxmax(), "state"]
        return {
            "text": f"{picked[0]} vs {picked[1]} - {winner} pulled more visitors over the year.",
            "table": _tidy(table),
            "note": None,
        }

    # --- best month for a state --------------------------------------------
    asks_about_timing = any(word in lowered for word in SEASON_WORDS) or re.search(
        r"\bwhen\b", lowered
    )
    if mentioned and asks_about_timing:
        state = mentioned[0]
        rows = df[df["state"] == state]
        busiest = rows.loc[rows["total_tourists"].idxmax()]
        quietest = rows.loc[rows["total_tourists"].idxmin()]
        table = (
            rows[["month", "month_num", "total_tourists", "footfall_index"]]
            .sort_values("month_num")
            .drop(columns="month_num")
            .reset_index(drop=True)
        )
        return {
            "text": (
                f"{state} peaks in {busiest['month']} "
                f"({busiest['total_tourists']:,.0f} visitors, index {busiest['footfall_index']:.0f}). "
                f"Quietest month is {quietest['month']}."
            ),
            "table": _tidy(table),
            "note": "Index 100 means an average month for that state, so under 100 is a quieter time to go.",
        }

    # --- which state in a given month --------------------------------------
    if month_num and not mentioned:
        rows = df[df["month_num"] == month_num]
        if rows.empty:
            return {"text": f"No rows for {month_name} in the current filter.", "table": None, "note": None}
        ranked = _rank(rows, column, how).head(find_count(text, 5))
        top = ranked.index[0]
        table = ranked.round(2).rename(label).reset_index()
        return {
            "text": f"In {month_name}, {top} leads on {label} with {_fmt(ranked.iloc[0], unit)}.",
            "table": _tidy(table),
            "note": None,
        }

    # --- a single state, single number -------------------------------------
    if mentioned and not any(word in lowered for word in ("top", "bottom", "worst", "rank")):
        state = mentioned[0]
        rows = df[df["state"] == state]
        if month_num:
            rows = rows[rows["month_num"] == month_num]
        if rows.empty:
            return {"text": f"Nothing recorded for {state} there.", "table": None, "note": None}

        value = rows[column].sum() if how == "sum" else rows[column].mean()
        if month_num:
            when = f" in {month_name}"
        else:
            when = " over the year" if how == "sum" else ""
        rank = int((_rank(df, column, how).index == state).argmax()) + 1

        table = (
            rows[["month", "total_tourists", "foreign_tourists", "tourism_revenue_inr_crore"]]
            .reset_index(drop=True)
        )
        return {
            "text": f"{state}: {_fmt(value, unit)} {label}{when}.",
            "table": _tidy(table),
            "note": f"That puts it at rank {rank} of {df['state'].nunique()} on {label}.",
        }

    # --- top / bottom N -----------------------------------------------------
    ascending = any(word in lowered for word in ("bottom", "worst", "least", "lowest", "fewest"))
    count = find_count(text, 5)
    ranked = _rank(df, column, how, ascending=ascending).head(count)
    if ranked.empty:
        return {"text": "Nothing to rank with the current filters.", "table": None, "note": None}

    direction = "Bottom" if ascending else "Top"
    table = ranked.round(2).rename(label).reset_index()
    table.insert(0, "rank", range(1, len(table) + 1))
    return {
        "text": (
            f"{direction} {len(ranked)} states by {label}: "
            f"{ranked.index[0]} at {_fmt(ranked.iloc[0], unit)}."
        ),
        "table": _tidy(table),
        "note": None if mentioned == [] else "Ignored the state you named - this reads as a ranking question.",
    }
