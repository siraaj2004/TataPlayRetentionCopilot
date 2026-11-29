"""Part A — Data Foundation: Audit, Clean, Store, Query.

Reads data/raw/*.csv, audits the raw tables, cleans them in pandas
(no missing value is filled in this Part — imputation belongs inside
the Part B pipeline, after the split), writes data/clean/*.csv and
data/tataplay.db, and runs the four queries in sql/queries.sql.

Run from the repository root:
    python -m src.part_a_data_foundation
    python run_project.py --part a
"""
import pandas as pd

from .audit_data import audit_recharges, audit_subscribers
from .clean_data import clean_recharges, clean_subscribers
from .database import save_clean_tables, write_database
from .sql_runner import run_queries

RAW = "data/raw"


def run_part_a():
    """Run the whole of Part A, in order: audit, clean, save, store, query."""
    subs_raw = pd.read_csv(f"{RAW}/subscribers.csv")
    rech_raw = pd.read_csv(f"{RAW}/recharges.csv")
    plans_raw = pd.read_csv(f"{RAW}/plans.csv")

    audit_subscribers(subs_raw)
    audit_recharges(rech_raw, subs_raw)

    subs = clean_subscribers(subs_raw)
    rech = clean_recharges(rech_raw, subs)

    save_clean_tables(subs, rech, plans_raw)
    write_database(subs, rech, plans_raw)
    run_queries(subs, rech, plans_raw)

    print("\nPart A complete.")


__all__ = ["run_part_a"]
