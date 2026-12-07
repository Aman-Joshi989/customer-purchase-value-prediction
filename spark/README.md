# PySpark feature pipeline

The same customer-level feature transformation as the pandas notebook, rewritten in PySpark so it
runs over a distributed dataset instead of in memory, and **validated against the pandas output
row for row**.

```bash
python spark_pipeline.py --data ../online_retail_II.csv --out spark_features
```

## Parity

A reimplementation is only worth anything if it produces the same answer. Both versions were run
over the full 1.07M-line file and compared across all 4,933 customers:

| Column | Max absolute difference |
|---|---|
| recency_days | 0 |
| tenure_days | 0 |
| frequency | 0 |
| monetary | 4.3e-10 |
| total_items | 0 |
| distinct_products | 0 |
| avg_unit_price | 2.3e-13 |
| max_order_value | 1.1e-11 |
| avg_order_value | 6.8e-12 |
| future_spend | 2.7e-10 |

Remaining differences are float summation order, not logic.

## The bug parity caught

The first version used Spark's `datediff()` for recency and tenure. Every customer came out
**exactly one day different** from pandas.

`datediff()` counts calendar-day boundaries. Pandas' `timedelta.days` counts whole 24-hour
periods. For a customer whose last purchase was 2011-05-31 14:30, with a cutoff of 2011-06-01
00:00, `datediff` returns 1 and pandas returns 0.

Neither is wrong in general — but silently shifting a feature by a day across every row is the
kind of discrepancy that survives into production, because nothing errors. It is only visible if
you compare. The pipeline now floors the second difference to match the reference, with the
reason recorded in a comment beside it.

## Spark-specific choices

- **Modal country** is resolved with a window function ordered by count then name, so ties break
  deterministically. `groupBy().mode()` has no direct Spark equivalent and an arbitrary pick would
  make runs non-reproducible.
- **Per-invoice totals are computed before the customer aggregation**, so `max_order_value` is a
  genuine basket maximum rather than the largest single line.
- `shuffle.partitions` is set to 16 rather than the default 200; at this data size the default
  spends more time scheduling than computing.

## Honest scale note

1.07M rows is not big data, and this runs in **11 seconds on a single machine** — pandas is
faster here. The point of this pipeline is that the transformation is expressed in a way that
would scale without change, and that the rewrite was verified rather than assumed.
