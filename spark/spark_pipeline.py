"""Customer feature pipeline in PySpark.

Same transformation as the pandas version in the purchase-value project, rewritten
for Spark so it runs over a distributed dataset rather than in memory. Validated by
comparing its output against the pandas result row for row.
"""
import argparse, time
from pyspark.sql import SparkSession, functions as F, Window

def build(spark, path, feature_end="2011-06-01", target_end="2011-12-01"):
    df = (spark.read.option("header", True).option("inferSchema", True)
               .option("encoding", "ISO-8859-1").csv(path))
    df = df.toDF(*[c.strip().replace(" ", "_") for c in df.columns])

    df = (df.withColumn("InvoiceDate", F.to_timestamp("InvoiceDate"))
            .withColumn("Invoice", F.col("Invoice").cast("string"))
            .filter(~F.col("Invoice").startswith("C"))
            .filter(F.col("Customer_ID").isNotNull() & F.col("InvoiceDate").isNotNull())
            .filter((F.col("Quantity") > 0) & (F.col("Price") > 0))
            .withColumn("Customer_ID", F.col("Customer_ID").cast("int"))
            .withColumn("LineTotal", F.col("Quantity") * F.col("Price")))

    fe, te = F.lit(feature_end).cast("timestamp"), F.lit(target_end).cast("timestamp")
    feat = df.filter(F.col("InvoiceDate") < fe)
    targ = df.filter((F.col("InvoiceDate") >= fe) & (F.col("InvoiceDate") < te))

    # per-invoice totals, so max_order_value is a real basket maximum
    inv = (feat.groupBy("Customer_ID", "Invoice").agg(F.sum("LineTotal").alias("invoice_total")))
    max_order = inv.groupBy("Customer_ID").agg(F.max("invoice_total").alias("max_order_value"))

    # modal country per customer, resolved deterministically
    cc = feat.groupBy("Customer_ID", "Country").count()
    w = Window.partitionBy("Customer_ID").orderBy(F.desc("count"), F.asc("Country"))
    country = (cc.withColumn("rn", F.row_number().over(w)).filter("rn = 1")
                 .select("Customer_ID", F.col("Country").alias("country")))

    # NOTE: Spark's datediff() counts calendar-day boundaries, pandas' timedelta.days
    # counts whole 24-hour periods. They differ by one whenever a timestamp falls part
    # way through a day. Floor the second difference so this matches the pandas
    # reference exactly; see tests/test_parity.py.
    agg = feat.groupBy("Customer_ID").agg(
        F.floor((F.unix_timestamp(fe) - F.unix_timestamp(F.max("InvoiceDate"))) / 86400)
         .cast("int").alias("recency_days"),
        F.floor((F.unix_timestamp(fe) - F.unix_timestamp(F.min("InvoiceDate"))) / 86400)
         .cast("int").alias("tenure_days"),
        F.countDistinct("Invoice").alias("frequency"),
        F.sum("LineTotal").alias("monetary"),
        F.sum("Quantity").alias("total_items"),
        F.countDistinct("StockCode").alias("distinct_products"),
        F.avg("Price").alias("avg_unit_price"))

    X = (agg.join(max_order, "Customer_ID").join(country, "Customer_ID")
            .withColumn("avg_order_value", F.col("monetary") / F.col("frequency"))
            .withColumn("purchases_per_month",
                        F.col("frequency") / F.greatest(F.col("tenure_days") / 30, F.lit(1.0)))
            .withColumn("days_between_orders",
                        F.col("tenure_days") / F.greatest(F.col("frequency"), F.lit(1))))

    y = targ.groupBy("Customer_ID").agg(F.sum("LineTotal").alias("future_spend"))
    return (X.join(y, "Customer_ID", "left")
             .fillna({"future_spend": 0.0})
             .orderBy("Customer_ID"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="spark_features")
    a = ap.parse_args()

    spark = (SparkSession.builder.appName("retail-customer-features")
             .master("local[*]").config("spark.driver.memory", "3g")
             .config("spark.sql.shuffle.partitions", "16").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    t0 = time.perf_counter()
    out = build(spark, a.data)
    n = out.count()
    secs = time.perf_counter() - t0

    print(f"customers: {n:,}   elapsed: {secs:.1f}s   partitions: {out.rdd.getNumPartitions()}")
    out.show(5, truncate=False)
    out.coalesce(1).write.mode("overwrite").option("header", True).csv(a.out)
    print(f"written to {a.out}/")
    spark.stop()
