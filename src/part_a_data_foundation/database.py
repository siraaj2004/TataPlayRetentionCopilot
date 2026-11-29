"""Part A — store the clean tables in SQLite and save them as CSVs."""
import os
import sqlite3

CLEAN = "data/clean"
DB = "data/tataplay.db"


def save_clean_tables(subs, rech, plans_raw):
    """Save the three clean tables as data/clean/*.csv (plans unchanged)."""
    os.makedirs(CLEAN, exist_ok=True)
    subs.to_csv(f"{CLEAN}/subscribers.csv", index=False)
    rech.to_csv(f"{CLEAN}/recharges.csv", index=False)
    plans_raw.to_csv(f"{CLEAN}/plans.csv", index=False)
    print(f"\nsaved {CLEAN}/subscribers.csv ({len(subs)} rows)")
    print(f"saved {CLEAN}/recharges.csv ({len(rech)} rows)")
    print(f"saved {CLEAN}/plans.csv ({len(plans_raw)} rows, copied unchanged)")


def write_database(subs, rech, plans_raw):
    """Write the three clean tables to data/tataplay.db via to_sql."""
    conn = sqlite3.connect(DB)
    subs.to_sql("subscribers", conn, if_exists="replace", index=False)
    rech.to_sql("recharges", conn, if_exists="replace", index=False)
    plans_raw.to_sql("plans", conn, if_exists="replace", index=False)
    conn.close()
    print(f"\nwrote tables subscribers, recharges, plans to {DB}")
