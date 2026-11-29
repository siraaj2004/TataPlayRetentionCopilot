"""Part A — run the four queries in sql/queries.sql from Python."""
import sqlite3

import pandas as pd

DB = "data/tataplay.db"


def run_queries(subs, rech, plans_raw):
    """Run Q1-Q4 from sql/queries.sql, print them, and confirm one row
    of Q1 with a pandas groupby. Returns the four result frames."""
    conn = sqlite3.connect(DB)
    with open("sql/queries.sql") as f:
        sql_text = f.read()
    # strip -- comment lines so a ";" inside a comment cannot split a query
    sql_text = "\n".join(line for line in sql_text.splitlines()
                         if not line.strip().startswith("--"))
    queries = [q.strip() for q in sql_text.split(";") if q.strip()]
    assert len(queries) == 4, f"expected 4 queries, found {len(queries)}"
    results = [pd.read_sql_query(q, conn) for q in queries]
    conn.close()

    print("\n--- Q1 revenue by plan ---")
    print(results[0].to_string(index=False))
    # confirm one row of Q1 with a pandas groupby
    merged = (rech[rech["status"] == "success"]
              .merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
              .merge(plans_raw, on="plan_id"))
    q1_pd = (merged.groupby("plan_name").agg(
        total_revenue=("amount_inr", "sum"),
        avg_recharge=("amount_inr", "mean"),
        n_subscribers=("subscriber_id", "nunique")).reset_index()
        .sort_values("total_revenue", ascending=False))
    print("\nQ1 confirmed with pandas groupby:")
    print(q1_pd.to_string(index=False))
    assert list(results[0]["plan_name"]) == list(q1_pd["plan_name"])
    assert list(results[0]["total_revenue"]) == list(q1_pd["total_revenue"])

    print("\n--- Q2 subscribers who never successfully recharged ---")
    q2 = results[1]
    print(f"count: {len(q2)}; of whom tenure_months = 0: {int((q2['tenure_months'] == 0).sum())}")

    print("\n--- Q3 ranking within a city ---")
    q3 = results[2]
    rank1 = q3[q3["rnk"] == 1].groupby("city").size()
    print("subscribers with RANK() = 1 per city:")
    print(rank1.to_string())
    print(f"ROW_NUMBER() = 1 per city: {int((q3['row_num'] == 1).sum())} (one per city)")
    print("Kolkata first four rows:")
    print(q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

    print("\n--- Q4 running total for TP00010 ---")
    print(results[3].to_string(index=False))
    print(f"Q4 rows: {len(results[3])}; final running total: {results[3]['running_total'].iloc[-1]}")
    return results
