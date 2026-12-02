import os
import pandas as pd

OUT = "outputs/validation_report.csv"


def _check(name, table, count, detail):
    return {
        "check": name,
        "table": table,
        "count": int(count),
        "detail": detail
    }


def build_validation_report(
    subs_raw, rech_raw, tickets_raw, subs, rech, plans_raw=None
):
    if plans_raw is None:
        raise ValueError("plans_raw is required for plan validation")

    allowed_cities = {
        "Bengaluru", "Chennai", "Delhi", "Hyderabad",
        "Kolkata", "Mumbai", "Pune"
    }

    allowed_auto = {"Yes", "No"}
    allowed_payments = {"UPI", "Card", "NetBanking", "Cash"}
    allowed_status = {"success", "failed", "pending"}
    allowed_categories = {
        "billing", "signal", "plan_change", "cancellation"
    }

    plan_ids = set(plans_raw["plan_id"].dropna())
    clean_ids = set(subs["subscriber_id"].dropna())
    raw_sub_ids = set(subs_raw["subscriber_id"].dropna())

    amount = pd.to_numeric(rech["amount_inr"], errors="coerce")
    raw_amount = pd.to_numeric(
        rech_raw["amount_inr"], errors="coerce"
    )

    valid_payment = (
        subs["payment_mode"].isin(allowed_payments)
        | subs["payment_mode"].isna()
    )

    valid_age = (
        subs["age"].between(10, 100)
        | subs["age"].isna()
    )

    # Numeric values and genuine missing values are accepted.
    valid_amount = (
        rech["amount_inr"].isna() | amount.notna()
    )

    valid_dates = pd.to_datetime(
        rech["recharge_date"], errors="coerce"
    )

    # Deduplicate raw recharge data before counting orphan records.
    raw_recharge_dedup = rech_raw.drop_duplicates()

    raw_orphans = (
        raw_recharge_dedup["subscriber_id"].notna()
        & ~raw_recharge_dedup["subscriber_id"].isin(raw_sub_ids)
    )

    # Missing ticket IDs are counted separately from orphan IDs.
    ticket_orphans = (
        tickets_raw["subscriber_id"].notna()
        & ~tickets_raw["subscriber_id"].isin(clean_ids)
    )

    rows = [
        # 1–14: Subscribers

        _check(
            "subscribers_raw_rows", "subscribers",
            len(subs_raw), "Raw subscriber row count"
        ),

        _check(
            "subscribers_duplicates", "subscribers",
            subs_raw.duplicated().sum(),
            "Exact duplicate raw subscriber rows"
        ),

        _check(
            "subscribers_clean_rows", "subscribers",
            len(subs), "Clean subscriber row count"
        ),

        _check(
            "subscribers_city_valid", "subscribers",
            subs["city"].isin(allowed_cities).sum(),
            "Clean city belongs to the seven allowed cities"
        ),

        _check(
            "subscribers_auto_renew_valid", "subscribers",
            subs["auto_renew"].isin(allowed_auto).sum(),
            "Clean auto_renew is Yes or No"
        ),

        _check(
            "subscribers_churned_valid", "subscribers",
            subs["churned"].isin([0, 1]).sum(),
            "Clean churned is 0 or 1"
        ),

        _check(
            "subscribers_plan_id_valid", "subscribers",
            subs["plan_id"].isin(plan_ids).sum(),
            "Clean plan ID exists in plans"
        ),

        _check(
            "subscribers_payment_mode_valid", "subscribers",
            valid_payment.sum(),
            "Payment mode is allowed or genuinely missing"
        ),

        _check(
            "subscribers_age_valid", "subscribers",
            valid_age.sum(),
            "Age is between 10 and 100 or missing"
        ),

        _check(
            "subscribers_age_numeric_dtype", "subscribers",
            pd.api.types.is_numeric_dtype(subs["age"]),
            "Age has numeric pandas dtype (1=pass, 0=fail)"
        ),

        _check(
            "subscribers_churned_numeric_dtype", "subscribers",
            pd.api.types.is_numeric_dtype(subs["churned"]),
            "Churned has numeric pandas dtype (1=pass, 0=fail)"
        ),

        _check(
            "subscribers_plan_foreign_key", "subscribers",
            subs["plan_id"].isin(plan_ids).sum(),
            "Subscriber plan IDs exist in plans"
        ),

        _check(
            "subscribers_missing_age", "subscribers",
            subs["age"].isna().sum(),
            "Missing ages retained for Part B imputation"
        ),

        _check(
            "subscribers_missing_payment_mode", "subscribers",
            subs["payment_mode"].isna().sum(),
            "Missing payment modes retained"
        ),

        # 15–26: Recharges

        _check(
            "recharges_raw_rows", "recharges",
            len(rech_raw), "Raw recharge row count"
        ),

        _check(
            "recharges_duplicates", "recharges",
            rech_raw.duplicated().sum(),
            "Exact duplicate raw recharge rows"
        ),

        _check(
            "recharges_clean_rows", "recharges",
            len(rech), "Clean recharge row count"
        ),

        _check(
            "recharges_raw_orphans", "recharges",
            raw_orphans.sum(),
            "Orphan recharge rows after deduplication"
        ),

        _check(
            "recharges_status_valid", "recharges",
            rech["status"].isin(allowed_status).sum(),
            "Status is success, failed or pending"
        ),

        _check(
            "recharges_amount_numeric_or_missing", "recharges",
            valid_amount.sum(),
            "Amount is numeric or genuinely missing"
        ),

        _check(
            "recharges_amount_numeric_dtype", "recharges",
            pd.api.types.is_numeric_dtype(rech["amount_inr"]),
            "Amount has numeric pandas dtype (1=pass, 0=fail)"
        ),

        _check(
            "recharges_date_parseable", "recharges",
            valid_dates.notna().sum(),
            "Clean recharge dates parse successfully"
        ),

        _check(
            "recharges_date_datetime_dtype", "recharges",
            pd.api.types.is_datetime64_any_dtype(
                rech["recharge_date"]
            ),
            "Recharge date has datetime dtype (1=pass, 0=fail)"
        ),

        _check(
            "recharges_negative_amounts_raw", "recharges",
            (raw_amount < 0).sum(),
            "Negative raw amounts flagged"
        ),

        _check(
            "recharges_negative_amounts_clean", "recharges",
            (amount < 0).sum(),
            "Negative clean amounts flagged"
        ),

        _check(
            "recharges_subscriber_foreign_key", "recharges",
            rech["subscriber_id"].isin(clean_ids).sum(),
            "Every clean recharge references a clean subscriber"
        ),

        # 27–30: Tickets

        _check(
            "tickets_raw_rows", "tickets",
            len(tickets_raw), "Raw ticket row count"
        ),

        _check(
            "tickets_orphan_subscriber_id", "tickets",
            ticket_orphans.sum(),
            "Non-missing ticket subscriber IDs absent from clean subscribers"
        ),

        _check(
            "tickets_missing_subscriber_id", "tickets",
            tickets_raw["subscriber_id"].isna().sum(),
            "Tickets with missing subscriber IDs"
        ),

        _check(
            "tickets_true_category_valid", "tickets",
            tickets_raw["true_category"].isin(
                allowed_categories
            ).sum(),
            "Ticket category belongs to the four allowed labels"
        ),
    ]

    report = pd.DataFrame(
        rows,
        columns=["check", "table", "count", "detail"]
    )

    assert len(report) == 30, (
        f"Expected 30 checks, got {len(report)}"
    )

    assert report["check"].is_unique, (
        "Duplicate validation check names found"
    )

    return report


def write_validation_report(
    subs_raw, rech_raw, tickets_raw, subs, rech, plans_raw=None
):
    os.makedirs("outputs", exist_ok=True)

    report = build_validation_report(
        subs_raw,
        rech_raw,
        tickets_raw,
        subs,
        rech,
        plans_raw
    )

    report.to_csv(OUT, index=False)

    print(f"\nValidation report saved: {OUT}")
    print("Total checks:", len(report))
    print(report.to_string(index=False))

    return report
