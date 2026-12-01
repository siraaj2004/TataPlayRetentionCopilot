
import pandas as pd
from pathlib import Path


def validation_report(s, r, p, tickets=None):

    results = []

    def check(name, passed, details):
        results.append({
            "check": name,
            "status": "PASS" if passed else "FAIL",
            "details": details
        })

    # Primary key checks
    for name, df, key in [
        ("Subscribers", s, "subscriber_id"),
        ("Recharges", r, "recharge_id"),
        ("Plans", p, "plan_id")
    ]:

        if key not in df.columns:
            check(f"{name} key exists", False, key)
            continue

        missing = int(df[key].isna().sum())
        duplicate = int(df[key].duplicated().sum())

        check(
            f"{name} missing IDs",
            missing == 0,
            f"{missing} of {len(df)}"
        )

        check(
            f"{name} duplicate IDs",
            duplicate == 0,
            f"{duplicate} of {len(df)}"
        )

    # Dynamic plan IDs
    if "plan_id" in s.columns and "plan_id" in p.columns:

        invalid = ~s["plan_id"].isin(p["plan_id"].dropna())

        check(
            "Valid plan IDs",
            not invalid.any(),
            f"{invalid.sum()} of {len(s)}"
        )

    # Orphan recharge subscribers
    if "subscriber_id" in r.columns and "subscriber_id" in s.columns:

        orphan = (
            r["subscriber_id"].notna() &
            ~r["subscriber_id"].isin(s["subscriber_id"].dropna())
        )

        check(
            "Recharge orphan IDs",
            not orphan.any(),
            f"{orphan.sum()} of {len(r)}"
        )

    # Data type checks
    for name, df, col in [
        ("Subscriber age", s, "age"),
        ("Recharge amount", r, "recharge_amount")
    ]:

        valid = (
            col in df.columns and
            pd.api.types.is_numeric_dtype(df[col])
        )

        check(
            f"{name} numeric dtype",
            valid,
            str(df[col].dtype) if col in df.columns else "Column missing"
        )

    # Ticket checks
    if tickets is not None:

        missing = tickets["subscriber_id"].isna()

        orphan = (
            tickets["subscriber_id"].notna() &
            ~tickets["subscriber_id"].isin(s["subscriber_id"].dropna())
        )

        check(
            "Ticket missing subscriber IDs",
            not missing.any(),
            f"{missing.sum()} of {len(tickets)}"
        )

        check(
            "Ticket orphan subscriber IDs",
            not orphan.any(),
            f"{orphan.sum()} of {len(tickets)}"
        )

    report = pd.DataFrame(results)

    Path("outputs").mkdir(exist_ok=True)
    report.to_csv("outputs/validation_report.csv", index=False)

    print("\nVALIDATION RESULTS")
    print(report.to_string(index=False))

    return report
