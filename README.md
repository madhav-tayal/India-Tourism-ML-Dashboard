# India Tourism Analytics

One year of state-wise Indian tourism data, turned into something you can
actually click around in: a pipeline that pulls and cleans the raw sheet, a
model that estimates monthly tourism revenue from footfall, and a Streamlit
dashboard on top of both.

![The dashboard](assets/dashboard.png)

I started this because most of my earlier projects stopped at "train a model,
print the accuracy, close the notebook". I wanted the whole thing end to end -
ingestion, cleaning, features, a model with honest numbers attached to it, and
a front end that someone who has never opened a notebook could still use.

---

## Running it

```bash
pip install -r requirements.txt
python main.py                 # clean -> features -> train
streamlit run dashboard/app.py
```

`main.py` writes `data/processed/cleaned_tourism.csv` and
`models/tourism_model.pkl`, and the dashboard reads both. Both files are
committed, so if you only want to look at the dashboard you can skip straight
to the last line.

The dataset comes from Kaggle
([india-tourism-dataset-2025](https://www.kaggle.com/datasets/aishwaryapatidar/india-tourism-dataset-2025)).
A copy of the raw CSV lives in `data/raw/`, so the Kaggle API is optional -
`pip install kaggle`, drop your token in `~/.kaggle/kaggle.json` and run
`python main.py --refresh` if you want to pull it fresh. Without a token the
pipeline prints a warning and carries on with the local copy, which is what I
wanted: nobody should have to set up credentials to run someone else's repo.

```bash
python main.py --refresh      # force a fresh download
python main.py --skip-train   # rebuild the processed CSV only
pytest -q                     # 13 checks over the pipeline and the query box
```

---

## Layout

```
├── config/config.yaml      paths, feature list, model settings
├── data/
│   ├── raw/                the Kaggle file, committed
│   └── processed/          what main.py writes
├── src/
│   ├── ingestion.py        kaggle download + local fallback
│   ├── preprocessing.py    column names, types, duplicates, old state names
│   ├── feature_engg.py     growth, seasonality, shares
│   ├── train.py            the ridge model + evaluation
│   └── predict.py          loading the model, projecting next year
├── dashboard/
│   ├── app.py              the Streamlit app
│   ├── charts.py           plotly styling in one place
│   └── query.py            the keyword-matching question box
├── tests/
├── models/                 the pickled model + metrics.json
└── main.py
```

Nothing hard-codes a path. `config/config.yaml` holds them and `src/config.py`
resolves everything relative to the project root, so the scripts behave the
same whether you run them from the root or from inside `src/`.

---

## The model

**It predicts monthly tourism revenue (in ₹ crore) for a state**, from the
state, the month, the domestic/foreign visitor split and the main purpose of
visit. Plain ridge regression with one-hot encoded state and purpose - with 432
rows anything heavier just memorises the 36 states, and I tried: a random
forest and gradient boosting both scored *worse* in cross validation than the
linear model.

Evaluated by holding out November and December rather than a random split, so
the model never sees a month it is being asked about:

| | R² | MAE | MAPE |
|---|---|---|---|
| Ridge (this model) | **0.674** | ₹11.34 Cr | 43.7% |
| Baseline: each state's own average | -0.145 | ₹24.08 Cr | 143.2% |

5-fold CV on the whole year: R² 0.519 ± 0.064.

The baseline row is the one that matters to me. An R² on its own tells you
nothing; beating "just use the state's average" by that margin tells you the
model actually learnt the relationship between footfall and revenue.

### The leakage bit

The source sheet ships a lot of columns that look like great features and are
actually the answer in disguise - `revenue_per_tourist`, `annual_avg_revenue`,
`seasonality_index`, `seasonality_ratio`, `est_domestic_revenue_crore` and
friends are all computed *from* the revenue figure. Feeding them in gives you
an R² of 0.99 and a model that has learnt nothing at all. They are listed in
`LEAKY_COLUMNS` in `src/train.py`, excluded from the feature set, and there is
a test that fails if one ever sneaks back in.

`seasonality_index` being revenue-derived is also why the dashboard computes
its own `footfall_index` - if you want to know when a place is *crowded*, an
index built out of money is the wrong tool.

### What this model does not do

It does not forecast demand, and I am not going to pretend it does. There is
one year of data, and month-to-month footfall in it has a lag-1 correlation of
roughly 0.00 - it is noise. Fitting a trend line through that would produce a
confident-looking chart with nothing behind it.

So the Forecast tab splits the job honestly. The footfall projection is
seasonal-naive: next year repeats this year's shape, scaled by a growth
assumption **you** set with a slider (it defaults to the dataset's own
year-on-year estimate for that state). The revenue line is the model reading
those projected visitor numbers, which is the part it is genuinely good at.

![The forecast tab](assets/forecast.png)

---

## The dashboard

Five tabs, all driven by the sidebar filters (states, month range, purpose of
visit):

- **Overview** - footfall through the year, domestic vs foreign split, revenue
  by month, why people travelled, and a row of callouts for the busiest state,
  the highest earner, the fastest growing one and so on.
- **Compare** - two to four states side by side. The chart indexes each state
  against its own average month, because otherwise Delhi just sits on top of
  Sikkim and you learn nothing. Plus a summary table and a seasonality heatmap.
- **Rankings** - rank all 36 states (or only your selection) by six different
  metrics, with the full table underneath and a CSV download.
- **Forecast** - the next 3 to 24 months for one state, with the growth
  assumption in your hands and the model's own scorecard in an expander.
- **Ask** - a question box. Keyword matching, not an LLM, and it says so. It
  handles "top 5 states by revenue", "best month to visit Kerala", "compare Goa
  and Rajasthan", "how many foreign tourists went to Delhi", short forms like
  "up vs mp", and admits it is stuck rather than guessing.

Chart colours come from a fixed colour-blind-safe sequence in
`dashboard/charts.py`, and no chart shows more than six or eight series - past
that the tail gets folded into "Other", because eight lines is already too many
to tell apart.

---

## Notes on the data

432 rows: 36 states and union territories × 12 months of 2025. No nulls, no
duplicates, which almost never happens with real tourism data - the cleaning
step in `src/preprocessing.py` is written defensively anyway (old state names
like Orissa and Pondicherry get renamed, missing numbers get filled from that
state's own median rather than a blanket forward fill across states).

Worth saying plainly: the figures look synthetic. The month-to-month movement
is close to random and the state totals sit in a narrower band than real Indian
tourism numbers do. That is fine for building the machinery, but do not quote
any number off this dashboard in an actual report.

---

## Things I want to add

- More than one year of data, at which point a real time-series model earns its
  place
- Deploy it somewhere so it is a link and not a `git clone`
- Let people upload their own CSV and have the pipeline run over it
- A proper NL layer on the Ask tab instead of keyword rules

If you spot something wrong - especially in the modelling - I would genuinely
like to hear about it.
