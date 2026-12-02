
"""Part A — audit raw tables and save structured audit results."""
import os
import pandas as pd

OUT = "outputs/audit_report.csv"


def _rows(table, items):
    return pd.DataFrame([
        {
            "check": name,
            "table": table,
            "count": int(count),
            "detail": detail
        }
        for name, count, detail in items
    ], columns=["check", "table", "count", "detail"])


def audit(df, name):
    print(f"\n--- AUDIT {name} ---")
    print("Shape:", df.shape)
    print("\nDtypes:\n", df.dtypes)
    print("\nMissing values:\n",
          pd.DataFrame({
              "missing_count": df.isna().sum(),
              "missing_pct": (df.isna().mean() * 100).round(2)
          }))

    rows = []
    for col in df.columns:
        rows.extend([
            {
                "check": f"{col}_dtype",
                "table": name,
                "count": 1,
                "detail": str(df[col].dtype)
            },
            {
                "check": f"{col}_missing_count",
                "table": name,
                "count": int(df[col].isna().sum()),
                "detail": f"Missing values in {col}"
            },
            {
                "check": f"{col}_missing_pct",
                "table": name,
                "count": float(round(df[col].isna().mean() * 100, 2)),
                "detail": f"Missing percentage in {col}"
            }
        ])

    return pd.DataFrame(
        rows, columns=["check", "table", "count", "detail"]
    )


def audit_subscribers(subs_raw):
    column_report = audit(subs_raw, "subscribers.csv (raw)")

    summary = _rows("subscribers", [
        ("raw_rows", len(subs_raw), "Raw subscriber rows"),
        ("exact_duplicates", subs_raw.duplicated().sum(),
         "Exact duplicate rows"),
        ("distinct_subscriber_id",
         subs_raw["subscriber_id"].nunique(),
         "Distinct subscriber IDs"),
        ("blank_age", subs_raw["age"].isna().sum(),
         "Missing ages"),
        ("age_outside_10_100",
         ((subs_raw["age"] < 10) | (subs_raw["age"] > 100)).sum(),
         "Ages outside 10-100"),
        ("blank_payment_mode",
         subs_raw["payment_mode"].isna().sum(),
         "Missing payment modes"),
        ("distinct_city_spellings",
         subs_raw["city"].nunique(),
         "Distinct raw city spellings"),
        ("distinct_auto_renew_spellings",
         subs_raw["auto_renew"].nunique(),
         "Distinct raw auto-renew spellings"),
        ("blank_next_cycle_recharge_inr",
         subs_raw["next_cycle_recharge_inr"].isna().sum(),
         "Missing next cycle recharge amounts"),
    ])

    return pd.concat([column_report, summary], ignore_index=True)


def audit_recharges(rech_raw, subs_raw):
    column_report = audit(rech_raw, "recharges.csv (raw)")
    amount = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")

    orphan = ~rech_raw["subscriber_id"].isin(
        subs_raw["subscriber_id"]
    )

    summary = _rows("recharges", [
        ("raw_rows", len(rech_raw), "Raw recharge rows"),
        ("exact_duplicates", rech_raw.duplicated().sum(),
         "Exact duplicate recharge rows"),
        ("distinct_recharge_id",
         rech_raw["recharge_id"].nunique(),
         "Distinct recharge IDs"),
        ("missing_amount",
         rech_raw["amount_inr"].isna().sum(),
         "Missing recharge amounts"),
        ("non_numeric_amounts",
         (rech_raw["amount_inr"].notna() & amount.isna()).sum(),
         "Non-numeric, non-missing recharge amounts"),
        ("negative_amounts", (amount < 0).sum(),
         "Negative recharge amounts flagged"),
        ("distinct_status_spellings",
         rech_raw["status"].nunique(),
         "Distinct raw status spellings"),
        ("orphan_subscriber_id", orphan.sum(),
         "Recharge rows with unknown subscriber IDs"),
    ])

    return pd.concat([column_report, summary], ignore_index=True)


def audit_tickets(tickets_raw, subs_raw):
    column_report = audit(tickets_raw, "tickets.csv (raw)")

    orphan = ~tickets_raw["subscriber_id"].isin(
        subs_raw["subscriber_id"]
    )

    summary = _rows("tickets", [
        ("raw_rows", len(tickets_raw), "Raw ticket rows"),
        ("exact_duplicates", tickets_raw.duplicated().sum(),
         "Exact duplicate ticket rows"),
        ("distinct_ticket_id",
         tickets_raw["ticket_id"].nunique(),
         "Distinct ticket IDs"),
        ("orphan_subscriber_id", orphan.sum(),
         "Ticket rows with unknown subscriber IDs"),
        ("unreadable_text",
         (tickets_raw["text"].astype("string").str.strip() == "...").sum(),
         "Tickets with unreadable text"),
        ("missing_subscriber_id",
         tickets_raw["subscriber_id"].isna().sum(),
         "Tickets with missing subscriber IDs"),
    ])

    return pd.concat([column_report, summary], ignore_index=True)


def write_audit_report(*audit_frames):
    os.makedirs("outputs", exist_ok=True)

    report = pd.concat(audit_frames, ignore_index=True)
    report.to_csv(OUT, index=False)

    print(f"\nWrote {OUT}: {len(report)} audit rows")
    return report
