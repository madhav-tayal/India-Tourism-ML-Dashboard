"""India tourism dashboard.

Run it from the project root:

    streamlit run dashboard/app.py
"""

import sys
from datetime import datetime
from pathlib import Path

# so `import src...` works when streamlit runs this file directly
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json

import pandas as pd
import streamlit as st

from dashboard import charts, query
from src.config import load_config, project_path
from src.predict import default_growth, forecast_state, load_model
from src.preprocessing import MONTH_ORDER

CFG = load_config()

st.set_page_config(
    page_title=CFG["dashboard"]["title"],
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# A few tweaks Streamlit does not give you out of the box.
st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px;}
      h1 {font-size: 2rem !important; letter-spacing: -0.02em;}
      h2 {font-size: 1.15rem !important; margin-top: 0.4rem;}
      [data-testid="stMetricValue"] {font-size: 1.5rem;}
      [data-testid="stMetricLabel"] {color: #52514e;}
      .lede {color: #52514e; font-size: 0.95rem; margin-top: -0.6rem;}
      .callout {border-left: 3px solid #2a78d6; padding: 0.1rem 0 0.1rem 0.75rem;
                margin-bottom: 0.9rem;}
      .callout .k {color: #52514e; font-size: 0.8rem; text-transform: uppercase;
                   letter-spacing: 0.04em;}
      .callout .v {font-size: 1.05rem; font-weight: 600; color: #0b0b0b;}
      .callout .s {color: #52514e; font-size: 0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- data loading

@st.cache_data(show_spinner="Loading the processed data...")
def get_data():
    path = project_path(CFG["data"]["processed_file"])
    if not path.exists():
        return None, None
    df = pd.read_csv(path)
    df["month"] = pd.Categorical(df["month"], categories=MONTH_ORDER, ordered=True)
    return df, datetime.fromtimestamp(path.stat().st_mtime)


@st.cache_data(show_spinner=False)
def get_metrics():
    path = project_path(CFG["model"]["metrics_path"])
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def get_model():
    try:
        return load_model(CFG)
    except FileNotFoundError:
        return None


df, refreshed_at = get_data()
if df is None:
    st.title("India Tourism Analytics")
    st.error(
        "No processed data yet. Run the pipeline first:\n\n"
        "```\npython main.py\n```"
    )
    st.stop()

metrics = get_metrics()
model = get_model()
ALL_STATES = sorted(df["state"].unique())


# -------------------------------------------------------------------- sidebar

st.sidebar.markdown("### Filters")

defaults = [s for s in CFG["dashboard"]["default_states"] if s in ALL_STATES]
if not defaults:
    defaults = ALL_STATES[:5]

if "states" not in st.session_state:
    st.session_state.states = defaults

pick_all, pick_top, pick_reset = st.sidebar.columns(3)
if pick_all.button("All", width="stretch", help="Select every state"):
    st.session_state.states = ALL_STATES
if pick_top.button("Top 10", width="stretch", help="Ten busiest states"):
    st.session_state.states = list(
        df.groupby("state")["total_tourists"].sum().nlargest(10).index
    )
if pick_reset.button("Reset", width="stretch", help="Back to the default picks"):
    st.session_state.states = defaults

selected_states = st.sidebar.multiselect(
    "States and UTs", ALL_STATES, key="states", placeholder="Pick at least one state"
)

first_month, last_month = st.sidebar.select_slider(
    "Months",
    options=MONTH_ORDER,
    value=(MONTH_ORDER[0], MONTH_ORDER[-1]),
)

purposes = sorted(df["purpose_of_visit"].dropna().unique())
selected_purposes = st.sidebar.multiselect(
    "Purpose of visit", purposes, default=purposes, placeholder="All purposes"
)

st.sidebar.divider()
st.sidebar.caption(
    f"{len(df):,} rows · {len(ALL_STATES)} states · data refreshed "
    f"{refreshed_at:%d %b %Y}"
)
if metrics:
    st.sidebar.caption(
        f"Model holdout R² {metrics['metrics']['holdout']['r2']:.2f} · "
        f"MAE Rs {metrics['metrics']['holdout']['mae']:.1f} Cr"
    )

month_from = MONTH_ORDER.index(first_month) + 1
month_to = MONTH_ORDER.index(last_month) + 1
if month_from > month_to:
    month_from, month_to = month_to, month_from

view = df[
    df["state"].isin(selected_states)
    & df["month_num"].between(month_from, month_to)
    & df["purpose_of_visit"].isin(selected_purposes or purposes)
]


# --------------------------------------------------------------------- header

st.title("India Tourism Analytics")
st.markdown(
    '<p class="lede">One year of state-wise footfall and tourism revenue, '
    "plus a model that turns visitor numbers into a revenue estimate.</p>",
    unsafe_allow_html=True,
)

if view.empty:
    st.warning("Nothing matches those filters. Widen the selection in the sidebar.")
    st.stop()

visitors = view["total_tourists"].sum()
revenue = view["tourism_revenue_inr_crore"].sum()
foreign_share = view["foreign_tourists"].sum() / visitors * 100
spend = revenue * 1e7 / visitors
national_share = view["total_tourists"].sum() / df["total_tourists"].sum() * 100

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Visitors", f"{visitors / 1e7:,.2f} Cr", border=True)
k2.metric("Tourism revenue", f"Rs {revenue:,.0f} Cr", border=True)
k3.metric(
    "Foreign share",
    f"{foreign_share:.1f}%",
    delta=f"{foreign_share - (df['foreign_tourists'].sum() / df['total_tourists'].sum() * 100):+.1f} pts vs all India",
    delta_color="off",
    border=True,
)
k4.metric("Spend per visitor", f"Rs {spend:,.0f}", border=True)
k5.metric(
    "Share of national footfall",
    f"{national_share:.1f}%",
    help=f"{view['state'].nunique()} of {len(ALL_STATES)} states are in the current selection",
    border=True,
)

st.write("")

overview_tab, compare_tab, rank_tab, forecast_tab, ask_tab = st.tabs(
    ["Overview", "Compare", "Rankings", "Forecast", "Ask"]
)


# -------------------------------------------------------------------- overview

with overview_tab:
    left, right = st.columns([2, 1], gap="large")

    with left:
        st.subheader("Footfall through the year")
        trend, folded = charts.monthly_trend(view, selected_states)
        st.plotly_chart(trend, width="stretch")
        if folded:
            st.caption(
                f"{len(folded)} smaller states rolled into *Other* to keep the "
                "lines readable: " + ", ".join(folded[:6])
                + ("..." if len(folded) > 6 else "")
            )

    with right:
        st.subheader("Why people travelled")
        st.plotly_chart(charts.purpose_split(view), width="stretch")

    st.divider()

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Domestic vs foreign")
        st.plotly_chart(charts.domestic_vs_foreign(view), width="stretch")
    with right:
        st.subheader("Revenue by month")
        st.plotly_chart(charts.revenue_by_month(view), width="stretch")

    st.divider()
    st.subheader("What stands out")

    by_state = view.groupby("state")
    busiest = by_state["total_tourists"].sum().idxmax()
    richest = by_state["tourism_revenue_inr_crore"].sum().idxmax()
    growing = by_state["annual_growth_pct"].mean().idxmax()
    most_foreign = by_state["foreign_share"].mean().idxmax()
    monthly = view.groupby("month_num")["total_tourists"].sum()
    peak_month = MONTH_ORDER[int(monthly.idxmax()) - 1]
    quiet_month = MONTH_ORDER[int(monthly.idxmin()) - 1]

    def callout(column, key, value, sub):
        column.markdown(
            f'<div class="callout"><div class="k">{key}</div>'
            f'<div class="v">{value}</div><div class="s">{sub}</div></div>',
            unsafe_allow_html=True,
        )

    c1, c2, c3 = st.columns(3)
    callout(
        c1, "Busiest state", busiest,
        f"{by_state['total_tourists'].sum().max() / 1e7:.2f} Cr visitors in view",
    )
    callout(
        c2, "Highest earner", richest,
        f"Rs {by_state['tourism_revenue_inr_crore'].sum().max():,.0f} Cr in tourism revenue",
    )
    callout(
        c3, "Fastest growing", growing,
        f"{by_state['annual_growth_pct'].mean().max():+.1f}% year on year, going by the dataset's own estimate",
    )

    c4, c5, c6 = st.columns(3)
    callout(
        c4, "Most international", most_foreign,
        f"{by_state['foreign_share'].mean().max():.1f}% of its visitors came from abroad",
    )
    callout(c5, "Peak month", peak_month, "Highest combined footfall in the selection")
    callout(c6, "Quietest month", quiet_month, "Cheapest time to travel, usually")

    with st.expander("Look at the underlying rows"):
        st.dataframe(
            view[
                ["state", "month", "domestic_tourists", "foreign_tourists",
                 "total_tourists", "tourism_revenue_inr_crore", "growth_rate",
                 "footfall_index", "purpose_of_visit"]
            ].sort_values(["state", "month"]),
            width="stretch",
            hide_index=True,
            height=340,
        )


# --------------------------------------------------------------------- compare

with compare_tab:
    st.subheader("Head to head")
    st.caption(
        "Two to four states at a time. The chart indexes each state against its "
        "own average month, otherwise a big state just sits on top of everything."
    )

    pool = selected_states if len(selected_states) >= 2 else ALL_STATES
    fallback = pool[:2]
    picked = st.multiselect(
        "States to compare",
        ALL_STATES,
        default=[s for s in (selected_states or ALL_STATES)][:3] or fallback,
        max_selections=4,
        key="compare_states",
    )

    if len(picked) < 2:
        st.info("Pick at least two states.")
    else:
        window = df[
            df["state"].isin(picked)
            & df["month_num"].between(month_from, month_to)
        ]
        st.plotly_chart(charts.indexed_compare(window, picked), width="stretch")

        summary = (
            window.groupby("state")
            .agg(
                visitors=("total_tourists", "sum"),
                revenue_cr=("tourism_revenue_inr_crore", "sum"),
                foreign_pct=("foreign_share", "mean"),
                avg_growth_pct=("annual_growth_pct", "mean"),
                spend_per_visitor=("revenue_per_tourist", "mean"),
            )
            .round(2)
            .reset_index()
        )
        summary["busiest_month"] = [
            window[window["state"] == s].sort_values("total_tourists").iloc[-1]["month"]
            for s in summary["state"]
        ]

        st.dataframe(
            summary,
            width="stretch",
            hide_index=True,
            column_config={
                "state": "State",
                "visitors": st.column_config.NumberColumn("Visitors", format="localized"),
                "revenue_cr": st.column_config.NumberColumn("Revenue (Rs Cr)", format="%.0f"),
                "foreign_pct": st.column_config.NumberColumn("Foreign %", format="%.1f"),
                "avg_growth_pct": st.column_config.NumberColumn("Growth % (YoY)", format="%.1f"),
                "spend_per_visitor": st.column_config.NumberColumn("Spend/visitor (Rs)", format="%.0f"),
                "busiest_month": "Busiest month",
            },
        )

        best = summary.loc[summary["visitors"].idxmax()]
        richest_here = summary.loc[summary["revenue_cr"].idxmax()]
        note = f"**{best['state']}** wins on footfall"
        if richest_here["state"] != best["state"]:
            note += f", but **{richest_here['state']}** earns more per season"
        st.markdown(note + ".")

        st.plotly_chart(charts.seasonality_heatmap(window, picked), width="stretch")


# -------------------------------------------------------------------- rankings

with rank_tab:
    metric_choice = st.selectbox(
        "Rank states by",
        [
            "Total visitors",
            "Tourism revenue",
            "Foreign visitors",
            "Share of foreign visitors",
            "Year-on-year growth",
            "Spend per visitor",
        ],
    )
    top_n = st.slider("How many states", 5, len(ALL_STATES), min(10, len(ALL_STATES)))
    whole_country = st.toggle(
        "Rank all states, not just the ones I picked", value=True
    )

    scope = df if whole_country else view
    scope = scope[scope["month_num"].between(month_from, month_to)]

    column, how, fmt, unit = {
        "Total visitors": ("total_tourists", "sum", "{:,.0f}", "Visitors"),
        "Tourism revenue": ("tourism_revenue_inr_crore", "sum", "{:,.0f}", "Revenue (Rs crore)"),
        "Foreign visitors": ("foreign_tourists", "sum", "{:,.0f}", "Foreign visitors"),
        "Share of foreign visitors": ("foreign_share", "mean", "{:.1f}", "Foreign share (%)"),
        "Year-on-year growth": ("annual_growth_pct", "mean", "{:+.1f}", "Growth (% year on year)"),
        "Spend per visitor": ("revenue_per_tourist", "mean", "{:,.0f}", "Spend per visitor (Rs)"),
    }[metric_choice]

    grouped = scope.groupby("state")[column]
    ranked = (grouped.sum() if how == "sum" else grouped.mean()).sort_values(ascending=False)

    st.plotly_chart(
        charts.ranking_bar(ranked.head(top_n), unit, fmt=fmt), width="stretch"
    )

    table = (
        scope.groupby("state")
        .agg(
            visitors=("total_tourists", "sum"),
            revenue_cr=("tourism_revenue_inr_crore", "sum"),
            foreign_pct=("foreign_share", "mean"),
            growth_pct=("annual_growth_pct", "mean"),
        )
        .round(2)
        .sort_values("visitors", ascending=False)
        .reset_index()
    )
    table.insert(0, "#", range(1, len(table) + 1))

    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        height=420,
        column_config={
            "#": st.column_config.NumberColumn(width="small"),
            "state": "State",
            "visitors": st.column_config.ProgressColumn(
                "Visitors",
                format="localized",
                min_value=0,
                max_value=float(table["visitors"].max()),
            ),
            "revenue_cr": st.column_config.NumberColumn("Revenue (Rs Cr)", format="%.0f"),
            "foreign_pct": st.column_config.NumberColumn("Foreign %", format="%.1f"),
            "growth_pct": st.column_config.NumberColumn("Growth % (YoY)", format="%.1f"),
        },
    )

    st.download_button(
        "Download this table as CSV",
        table.to_csv(index=False).encode("utf-8"),
        file_name="state_rankings.csv",
        mime="text/csv",
    )


# -------------------------------------------------------------------- forecast

with forecast_tab:
    if model is None:
        st.warning("No trained model found. Run `python main.py` and reload this page.")
    else:
        st.subheader("Next twelve months")
        st.caption(
            "The footfall projection repeats this year's seasonal shape scaled by "
            "a growth assumption. The revenue line is the trained model reading "
            "those projected visitor numbers."
        )

        c1, c2, c3 = st.columns([2, 1, 1])
        state = c1.selectbox(
            "State",
            ALL_STATES,
            index=ALL_STATES.index(selected_states[0]) if selected_states else 0,
        )
        horizon = c2.slider("Months ahead", 3, 24, CFG["dashboard"]["forecast_horizon"])
        suggested = default_growth(df, state)
        growth = c3.slider(
            "Annual growth %", -20.0, 30.0, float(suggested), 0.5,
            help=f"Suggested {suggested}% from this year's own numbers",
        )

        frame = forecast_state(df, state, growth_pct=growth, horizon=horizon, bundle=model)
        frame["visitors_lakh"] = frame["total_tourists"] / charts.LAKH

        actual = frame[frame["period"] == "Actual"]
        projected = frame[frame["period"] == "Projected"]

        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Projected visitors",
            f"{projected['total_tourists'].sum() / 1e7:.2f} Cr",
            delta=f"{(projected['total_tourists'].sum() / actual['total_tourists'].sum() - 1) * 100:+.1f}% vs recorded year",
            border=True,
        )
        m2.metric(
            "Projected revenue",
            f"Rs {projected['predicted_revenue'].sum():,.0f} Cr",
            delta=f"{(projected['predicted_revenue'].sum() / actual['tourism_revenue_inr_crore'].sum() - 1) * 100:+.1f}% vs recorded year",
            border=True,
        )
        m3.metric(
            "Model error, recorded year",
            f"Rs {abs(actual['predicted_revenue'].sum() - actual['tourism_revenue_inr_crore'].sum()):,.1f} Cr",
            help="How far the model's revenue estimate lands from the recorded "
                 "total for this state, added up over the twelve months we have",
            border=True,
        )

        st.plotly_chart(
            charts.forecast_lines(frame, "visitors_lakh", "Visitors (lakh)", " lakh"),
            width="stretch",
        )
        st.plotly_chart(
            charts.forecast_lines(frame, "predicted_revenue", "Revenue (Rs crore)", " Cr"),
            width="stretch",
        )

        st.download_button(
            f"Download the {state} forecast",
            frame.to_csv(index=False).encode("utf-8"),
            file_name=f"{state.lower().replace(' ', '_')}_forecast.csv",
            mime="text/csv",
        )

        if metrics:
            with st.expander("How good is this model, really?"):
                holdout = metrics["metrics"]["holdout"]
                baseline = metrics["metrics"]["baseline_state_average"]
                st.markdown(
                    f"""
- **Model** {metrics['model']}
- **Predicting** monthly tourism revenue in Rs crore
- **Held out** the last {metrics['rows']['holdout']} rows of the year, trained on {metrics['rows']['train']}
- **Holdout** R² {holdout['r2']}, MAE Rs {holdout['mae']} Cr, MAPE {holdout['mape_pct']}%
- **Same holdout, just using each state's average** R² {baseline['r2']}, MAE Rs {baseline['mae']} Cr
- **5-fold CV R²** {metrics['metrics']['cv_r2_mean']} ± {metrics['metrics']['cv_r2_std']}

Columns like `revenue_per_tourist` and `annual_avg_revenue` are derived from
revenue itself, so they are kept out of the feature set. Leaving them in gives
you an R² of 0.99 and a model that has learnt nothing.

One more caveat worth being upfront about: there is a single year of data and
month-to-month footfall in it is close to random, so nothing here can honestly
claim to forecast *demand*. The growth slider is your assumption, not the
model's.
"""
                )


# ------------------------------------------------------------------------ ask

with ask_tab:
    st.subheader("Ask the data something")
    st.caption(
        "Keyword matching, not a chatbot. It handles rankings, best months, "
        "single-state numbers and two-state comparisons. Questions here look at "
        "every state, narrowed only by the month and purpose filters."
    )

    if "question" not in st.session_state:
        st.session_state.question = "top 5 states by revenue"

    example_cols = st.columns(3)
    for i, example in enumerate(query.EXAMPLES[:6]):
        if example_cols[i % 3].button(example, key=f"eg{i}", width="stretch"):
            st.session_state.question = example

    question = st.text_input(
        "Your question", key="question", label_visibility="collapsed"
    )

    ask_scope = df[
        df["month_num"].between(month_from, month_to)
        & df["purpose_of_visit"].isin(selected_purposes or purposes)
    ]
    result = query.answer(question, ask_scope)
    st.markdown(f"**{result['text']}**")
    if result["note"]:
        st.caption(result["note"])
    if result["table"] is not None and not result["table"].empty:
        st.dataframe(result["table"], width="stretch", hide_index=True)


st.divider()
st.caption(
    "Data: India Tourism 2025 dataset (Kaggle) · built with Streamlit, "
    "scikit-learn and Plotly · rebuild everything with `python main.py`"
)
