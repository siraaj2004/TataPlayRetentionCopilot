"""Part A — Data Foundation: Audit, Clean, Store, Query.

Reads data/raw/*.csv, audits the raw tables, cleans them in pandas
(no missing value is filled in this Part — imputation belongs inside
the Part B pipeline, after the split), writes data/clean/*.csv and
data/tataplay.db, writes outputs/audit_report.csv (structured audit
figures for the raw tables) and outputs/validation_report.csv
(30 checks: row counts, per-field categorical/dtype validation and
foreign-key checks for recharges and tickets, negative-amount flags),
and runs the four queries in sql/queries.sql.

Run from the repository root:
    python -m src.part_a_data_foundation
    python run_project.py --part a
"""
import pandas as pd

from .audit_data import (
    audit_recharges,
    audit_subscribers,
    audit_tickets,
    write_audit_report,
)
from .clean_data import clean_recharges, clean_subscribers
from .database import save_clean_tables, write_database
from .sql_runner import run_queries
from .validation_report import write_validation_report

RAW = "data/raw"


def run_part_a():
    """Run the whole of Part A, in order: audit, clean, save, store, query."""
    subs_raw = pd.read_csv(f"{RAW}/subscribers.csv")
    rech_raw = pd.read_csv(f"{RAW}/recharges.csv")
    plans_raw = pd.read_csv(f"{RAW}/plans.csv")
    tickets_raw = pd.read_csv(f"{RAW}/tickets.csv")

    audit_subscribers_df = audit_subscribers(subs_raw)
    audit_recharges_df = audit_recharges(rech_raw, subs_raw)
    audit_tickets_df = audit_tickets(tickets_raw, subs_raw)
    # Structured audit report (added 2026-11-30): previously the
    # audit was printed only and nothing saved it.
    write_audit_report(audit_subscribers_df, audit_recharges_df,
                       audit_tickets_df)

    subs = clean_subscribers(subs_raw)
    rech = clean_recharges(rech_raw, subs)

    # Written validation report (added 2026-11-30): foreign-key
    # checks for recharges AND tickets, negative-amount flags, and
    # row counts before/after cleaning — see validation_report.py.
    write_validation_report(subs_raw, rech_raw, tickets_raw, subs, rech,
                            plans_raw)

    save_clean_tables(subs, rech, plans_raw)
    write_database(subs, rech, plans_raw)
    run_queries(subs, rech, plans_raw)

    print("\nPart A complete.")


__all__ = ["run_part_a"]
