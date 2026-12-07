# Customer Purchase Value Prediction

Predicting how much a retail customer will spend in the next six months, from their past
purchasing behaviour.

**Headline result:** tuned XGBoost reaches a cross-validated R² of **0.386** (95% CI 0.346–0.425)
against a mean-predictor baseline of −0.002, on a held-out test R² of 0.396.

---

## Data

[Online Retail II](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci) (UCI, CC0 public
domain) — 1,067,371 transaction lines from a UK online gift retailer, December 2009 to December 2011.

Cleaning removed 19,494 cancellation lines (invoice numbers prefixed `C`), 243,007 rows with no
customer ID, and rows with non-positive quantity or price. 805,549 lines remained (75.5%), covering
5,878 customers.

## Problem design

The dataset ships as invoice lines. I reframed it as a forward-looking customer-level regression:

- **Feature window** — all transactions before 2011-06-01
- **Target** — total spend per customer from 2011-06-01 to 2011-12-01

This gives a **time-based split**: the model is never shown a customer's future alongside their past.
A random train/test split on this data would leak, and would report a flattering score that does not
survive deployment.

Customers active in the feature window who bought nothing in the target window are retained with a
target of 0. They are 48.2% of the sample, and dropping them would quietly change the problem from
"how much will they spend" to "how much will returning customers spend".

## Features

Twelve customer-level features engineered from raw invoice lines:

| Group | Features |
|---|---|
| Recency / tenure | `recency_days`, `tenure_days`, `days_between_orders` |
| Frequency | `frequency`, `purchases_per_month` |
| Monetary | `monetary`, `avg_order_value`, `max_order_value`, `total_items` |
| Breadth | `distinct_products`, `avg_unit_price` |
| Geography | `country` |

The target is right-skewed (skew 23.9). Modelling `log1p(spend)` brings the skew to 0.12, so the
model predicts log spend and predictions are inverted with `expm1` when reported in currency.

## Method

- 5-fold cross-validation throughout
- Baseline: mean predictor, CV R² **−0.0021**
- Compared Gradient Boosting, Random Forest, XGBoost, LightGBM
- Tuned XGBoost with `RandomizedSearchCV`, 40 candidates over 6 parameters

## Results

| Model | CV R² | Std |
|---|---|---|
| Gradient Boosting | 0.3802 | ±0.0318 |
| Random Forest | 0.3490 | ±0.0385 |
| LightGBM | 0.3347 | ±0.0368 |
| XGBoost (untuned) | 0.2550 | ±0.0455 |
| **XGBoost (tuned)** | **0.3855** | 95% CI [0.3460, 0.4250] |

One-sample t-test of fold scores against the baseline: t = 27.26, **p = 1.08 × 10⁻⁵**.

Held-out test set: R² 0.396, MAE £670.

**Tuning was worth less than it looks.** Untuned XGBoost was the weakest of the four models
(0.2550); tuning lifted it to 0.3855. But untuned Gradient Boosting already scored 0.3802. Forty
search iterations bought 0.005 over an out-of-the-box model.

## Error analysis

Mean absolute error by actual-spend quintile:

| Quintile | MAE (£) |
|---|---|
| Q1 (lowest) | 26 |
| Q2 | 38 |
| Q3 | 133 |
| Q4 | 428 |
| Q5 (highest) | 2,719 |

Error grows by roughly 100× from the bottom quintile to the top. The model separates low from high
spenders reliably but cannot pin down the magnitude for the largest accounts — they are few, and
their spend is volatile.

**Strongest predictors** (correlation with log future spend): `recency_days` −0.478,
`days_between_orders` −0.458, `purchases_per_month` +0.390. How *recently* a customer bought
outperforms how much they have *ever* spent (`monetary`, +0.230).

## Does it actually rank? (tested, not assumed)

R² says how close predictions are; it does not say whether the *ordering* is useful. Since the
intended use is budget allocation, the ordering is what matters, so it is measured directly
(`ranking_evaluation.py`):

| Metric | Value |
|---|---|
| Spearman ρ | 0.647 (p = 3.4e-118) |
| Kendall τ | 0.495 (p = 1.2e-104) |
| Top-decile capture | **62.9%** of actual next-period revenue |
| Top-decile lift | **6.3×** over random |
| Top-2-decile capture | 73.2% (3.7× lift) |
| **Top-decile precision** | **61.2%** of predicted-top-decile customers are genuinely in the actual top decile (6.1× lift) |
| Bootstrap 95% CI on top-decile capture | [47.6%, 74.4%] |
| Bootstrap 95% CI on top-decile precision | [50.0%, 69.4%] |

**Capture and precision answer different questions.** Capture (62.9%) is the share of next-period
revenue sitting in the decile you contact. Precision (61.2%) is how many of those customers really
belong there. Both matter: high capture with low precision would mean the decile is carried by a
few lucky hits.

Revenue share by predicted decile:

| Decile | Share of actual revenue | Lift |
|---|---|---|
| 1 (highest predicted) | 62.9% | 6.29× |
| 2 | 10.3% | 1.03× |
| 3 | 9.6% | 0.95× |
| 4–10 | 17.2% combined | < 0.6× |

**Supports:** ranking customers for budget allocation. Contacting the top decile reaches 63% of
next-period revenue.

**Does not support:** per-customer revenue forecasting. MAE on the highest quintile is £2,719,
far too large to budget against individually.

### Bootstrap methodology

All intervals above resample the **test set** with replacement to its own size, recompute the
statistic on each resample, and take the 2.5th and 97.5th percentiles. 2,000 resamples for the
ranking metrics, 10,000 where cheaper. This is a percentile bootstrap over customers, so it
captures sampling variation in *which customers* ended up in the test set. It does not capture
variation from the train/test split itself or from the model-fitting process — a nested
bootstrap refitting the model on each resample would, at considerably more compute.

## A note on the confidence interval

The reported 95% CI [0.346, 0.425] is a t-interval across five cross-validation fold scores.
Those folds share training data and are therefore not independent samples, so this interval
**understates** true uncertainty about future performance. It is reported as a measure of fold-to-
fold variability, not as a prediction interval for unseen data. Repeated or nested CV would give
a better estimate.

## Limitations

1. One retailer, one product category, one two-year window. Nothing here shows the approach
   generalises.
2. A single time split. A rolling-origin backtest across several cut-off dates would test
   stability; this does not.
3. No marketing, pricing, or web-session data, so the model cannot separate customer intent from
   campaigns that drove the purchases.
4. 243,007 rows lacking a customer ID were dropped. If those are systematically different —
   guest checkouts, say — the sample is biased in a way this does not measure.

## PySpark implementation

The feature pipeline is also implemented in PySpark ([`spark/`](spark/)) and validated against the
pandas output across all 4,933 customers — all ten columns match to floating-point tolerance.
The parity check caught a real off-by-one: Spark's `datediff()` counts calendar boundaries where
pandas counts 24-hour periods, shifting recency and tenure by a day for every customer.

## Reproducing

```bash
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn scipy
# download online_retail_II.csv from the Kaggle link above, place it beside the notebook
jupyter notebook customer_purchase_value_prediction.ipynb
```

Random seed is fixed at 42 throughout.
