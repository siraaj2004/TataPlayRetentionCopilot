
import sqlite3
import pandas as pd
from pathlib import Path


def run_sql():

    conn = None

    try:
        conn = sqlite3.connect("data/tataplay.db")

        queries = [
            q.strip()
            for q in Path("sql/queries.sql").read_text().split(";")
            if q.strip()
        ]

        if len(queries) != 4:
            raise ValueError(
                f"Expected 4 queries, found {len(queries)}"
            )

        for i, query in enumerate(queries, 1):

            df = pd.read_sql_query(query, conn)

            if df.empty:
                print(f"FAIL: Query {i}: Empty result")
            else:
                print(f"PASS: Query {i}")
                print(df.to_string(index=False))

        # Total revenue comparison
        r = pd.read_sql_query("SELECT * FROM recharges", conn)

        pandas_total = r.loc[
            r["recharge_amount"] >= 0,
            "recharge_amount"
        ].sum()

        sql_total = pd.read_sql_query(
            """
            SELECT SUM(recharge_amount) AS revenue
            FROM recharges
            WHERE recharge_amount >= 0
            """,
            conn
        ).iloc[0, 0]

        assert abs(float(pandas_total) - float(sql_total)) < 0.001

        print("PASS: Total revenue reconciliation")

        # Plan-level revenue comparison
        pandas_plan = (
            r[r["recharge_amount"] >= 0]
            .groupby("plan_id")["recharge_amount"]
            .sum()
        )

        sql_plan = pd.read_sql_query(
            """
            SELECT plan_id, SUM(recharge_amount) AS revenue
            FROM recharges
            WHERE recharge_amount >= 0
            GROUP BY plan_id
            """,
            conn,
            index_col="plan_id"
        )["revenue"]

        comparison = pd.concat(
            [pandas_plan, sql_plan],
            axis=1,
            keys=["pandas", "sql"]
        ).fillna(0)

        assert (
            comparison["pandas"] - comparison["sql"]
        ).abs().max() < 0.001

        print("PASS: Plan-level revenue reconciliation")

    finally:
        if conn is not None:
            conn.close()
            print("Database connection closed.")
