"""Part A — audit the raw tables.

Prints shape, dtypes and missing count / % per column, plus the
brief's audit figures. No cleaning happens here.

Added 2026-11-30 (second audit): the audit functions now also
return a structured frame of check rows, and
write_audit_report() writes them to outputs/audit_report.csv —
previously the audit was printed only and nothing saved it.
"""
import os

import pandas as pd

OUT = "outputs/audit_report.csv"


def _rows(table, items):
    """One row per (check, count, detail)."""
    return pd.DataFrame(
        [{"check": name, "table": table, "count": int(count),
          "detail": detail} for name, count, detail in items],
        columns=["check", "table", "count", "detail"])

def audit(df, name):
    """Print shape, dtypes and missing count / % per column; return the table."""
    print(f"\n--- AUDIT {name} ---")
    print(f"shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("dtypes:")
    print(df.dtypes.to_string())
    miss = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print("missing values:")
    print(miss.to_string())
    return miss


def audit_subscribers(subs_raw):
    """Audit figures for raw subscribers.csv (brief references, exact)."""
    audit(subs_raw, "subscribers.csv (raw)")
    print(f"exact duplicate subscriber rows: {int(subs_raw.duplicated().sum())}")
    print(f"distinct subscriber_id: {subs_raw['subscriber_id'].nunique()}")
    print(f"blank age: {int(subs_raw['age'].isna().sum())}")
    print(f"age values outside 10-100: {int(((subs_raw['age'] < 10) | (subs_raw['age'] > 100)).sum())}")
    print(f"blank payment_mode: {int(subs_raw['payment_mode'].isna().sum())}")
    print(f"distinct raw city spellings: {subs_raw['city'].nunique()}")
    print(f"distinct raw auto_renew spellings: {subs_raw['auto_renew'].nunique()}")
    print(f"blank next_cycle_recharge_inr: {int(subs_raw['next_cycle_recharge_inr'].isna().sum())}")
    print(f"raw city spellings: {sorted(subs_raw['city'].dropna().unique())}")
    print(f"raw auto_renew spellings: {sorted(subs_raw['auto_renew'].dropna().unique())}")
    return _rows("subscribers", [
        ("raw_rows", len(subs_raw), "rows in data/raw/subscribers.csv"),
        ("exact_duplicates", int(subs_raw.duplicated().sum()), "exact duplicate rows"),
        ("distinct_subscriber_id", int(subs_raw["subscriber_id"].nunique()), "distinct subscriber_id"),
        ("blank_age", int(subs_raw["age"].isna().sum()), "blank age values"),
        ("age_outside_10_100", int(((subs_raw["age"] < 10) | (subs_raw["age"] > 100)).sum()), "age values outside 10-100"),
        ("blank_payment_mode", int(subs_raw["payment_mode"].isna().sum()), "blank payment_mode values"),
        ("distinct_city_spellings", int(subs_raw["city"].nunique()), "distinct raw city spellings"),
        ("distinct_auto_renew_spellings", int(subs_raw["auto_renew"].nunique()), "distinct raw auto_renew spellings"),
        ("blank_next_cycle_recharge_inr", int(subs_raw["next_cycle_recharge_inr"].isna().sum()), "blank next_cycle_recharge_inr values"),
    ])


def audit_recharges(rech_raw, subs_raw):
    """Audit figures for raw recharges.csv (brief references, exact)."""
    audit(rech_raw, "recharges.csv (raw)")
    print(f"exact duplicate recharge rows: {int(rech_raw.duplicated().sum())}")
    print(f"distinct recharge_id: {rech_raw['recharge_id'].nunique()}")
    non_numeric = pd.to_numeric(rech_raw["amount_inr"], errors="coerce").isna().sum()
    print(f"amount_inr values that are not plain numbers: {int(non_numeric)}")
    amount_num = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
    print(f"negative recharge amounts (flagged, never silently filled): "
          f"{int((amount_num < 0).sum())}")
    print(f"distinct raw status spellings: {rech_raw['status'].nunique()}")
    print(f"raw status spellings: {sorted(rech_raw['status'].dropna().unique())}")
    orphan = rech_raw[~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])]
    print(f"rows whose subscriber_id does not exist in subscribers.csv: {len(orphan)}")
    amount_num = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
    return _rows("recharges", [
        ("raw_rows", len(rech_raw), "rows in data/raw/recharges.csv"),
        ("exact_duplicates", int(rech_raw.duplicated().sum()), "exact duplicate rows"),
        ("distinct_recharge_id", int(rech_raw["recharge_id"].nunique()), "distinct recharge_id"),
        ("non_numeric_amounts", int(pd.to_numeric(rech_raw["amount_inr"], errors="coerce").isna().sum()), "amount_inr values that are not plain numbers"),
        ("negative_amounts", int((amount_num < 0).sum()), "negative recharge amounts"),
        ("distinct_status_spellings", int(rech_raw["status"].nunique()), "distinct raw status spellings"),
        ("orphan_subscriber_id", int(len(orphan)), "rows whose subscriber_id does not exist in subscribers.csv"),
    ])


def audit_tickets(tickets_raw, subs_raw):
    """Audit figures for raw tickets.csv, including foreign-key checks.

    tickets.csv carries its own subscriber_id column (the ground-truth
    subscriber for each ticket). A ticket whose subscriber_id does not
    exist in subscribers.csv is an orphan, exactly like an orphan
    recharge row.
    """
    audit(tickets_raw, "tickets.csv (raw)")
    print(f"exact duplicate ticket rows: {int(tickets_raw.duplicated().sum())}")
    print(f"distinct ticket_id: {tickets_raw['ticket_id'].nunique()}")
    orphan = tickets_raw[~tickets_raw["subscriber_id"].isin(subs_raw["subscriber_id"])]
    print(f"rows whose subscriber_id does not exist in subscribers.csv: {len(orphan)}")
    print(f"unreadable ticket texts ('...'): "
          f"{int((tickets_raw['text'].astype(str).str.strip() == '...').sum())}")
    print("true_category counts:")
    print(tickets_raw["true_category"].value_counts().to_string())
    orphan = tickets_raw[~tickets_raw["subscriber_id"].isin(subs_raw["subscriber_id"])]
    return _rows("tickets", [
        ("raw_rows", len(tickets_raw), "rows in data/raw/tickets.csv"),
        ("exact_duplicates", int(tickets_raw.duplicated().sum()), "exact duplicate rows"),
        ("distinct_ticket_id", int(tickets_raw["ticket_id"].nunique()), "distinct ticket_id"),
        ("orphan_subscriber_id", int(len(orphan)), "rows whose subscriber_id does not exist in subscribers.csv"),
        ("unreadable_text", int((tickets_raw["text"].astype(str).str.strip() == "...").sum()), "tickets with text '...'"),
        ("missing_subscriber_id", int(tickets_raw["subscriber_id"].isna().sum()), "tickets with no subscriber_id"),
    ])


def write_audit_report(*audit_frames):
    """Write outputs/audit_report.csv from the audit frames. Returns it."""
    os.makedirs("outputs", exist_ok=True)
    report = pd.concat(audit_frames, ignore_index=True)
    report.to_csv(OUT, index=False)
    print(f"\nwrote {OUT} ({len(report)} checks)")
    return report
