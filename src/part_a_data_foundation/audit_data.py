"""Part A — audit the raw tables.

Prints shape, dtypes and missing count / % per column, plus the
brief's audit figures. No cleaning happens here.
"""
import pandas as pd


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
