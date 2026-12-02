"""Part A — clean subscribers and recharges.
No missing-value imputation is performed here.
"""
import numpy as np
import pandas as pd

CITY_MAP = {
    "chennai": "Chennai", "madras": "Chennai",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "delhi": "Delhi", "new delhi": "Delhi",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata", "calcutta": "Kolkata",
}

AUTO_MAP = {
    "y": "Yes", "yes": "Yes",
    "n": "No", "no": "No"
}

PAYMENT_MAP = {
    "upi": "UPI",
    "card": "Card",
    "netbanking": "NetBanking",
    "cash": "Cash",
}


def clean_subscribers(subs_raw):
    subs = subs_raw.drop_duplicates().copy().reset_index(drop=True)

    # Standardise city names.
    city = subs["city"].astype("string").str.strip().str.lower()
    subs["city"] = city.map(CITY_MAP)

    if subs["city"].isna().any():
        raise ValueError("Missing or unmapped city values found")

    # Standardise auto-renew.
    auto = subs["auto_renew"].astype("string").str.strip().str.lower()
    subs["auto_renew"] = auto.map(AUTO_MAP)

    if subs["auto_renew"].isna().any():
        raise ValueError("Missing or invalid auto_renew values found")

    # Standardise payment mode without filling missing values.
    payment = (
        subs["payment_mode"].astype("string")
        .str.strip().str.lower()
    )
    subs["payment_mode"] = payment.map(PAYMENT_MAP)

    # Convert age to numeric; invalid values become missing.
    subs["age"] = pd.to_numeric(subs["age"], errors="coerce")
    invalid_age = (subs["age"] < 10) | (subs["age"] > 100)
    print("Invalid ages:", int(invalid_age.sum()))
    subs.loc[invalid_age, "age"] = np.nan

    # Validate churn values.
    subs["churned"] = pd.to_numeric(
        subs["churned"], errors="coerce"
    )

    if not subs["churned"].dropna().isin([0, 1]).all():
        raise ValueError("Invalid churned values found")

    print("\nSubscribers after cleaning:", len(subs))
    print("City counts:\n", subs["city"].value_counts())
    print("Auto-renew counts:\n", subs["auto_renew"].value_counts())
    print("Missing ages:", int(subs["age"].isna().sum()))
    print("Missing payment modes:",
          int(subs["payment_mode"].isna().sum()))

    return subs


def clean_recharges(rech_raw, subs):
    rech = rech_raw.drop_duplicates().copy().reset_index(drop=True)

    # Remove recharge records without a valid subscriber.
    valid_ids = set(subs["subscriber_id"])
    orphan = ~rech["subscriber_id"].isin(valid_ids)

    print("Orphan recharge rows:", int(orphan.sum()))
    rech = rech.loc[~orphan].copy().reset_index(drop=True)

    # Standardise status.
    rech["status"] = (
        rech["status"].astype("string")
        .str.strip().str.lower()
    )

    # Convert amounts to numeric. Do not impute missing values.
    rech["amount_inr"] = pd.to_numeric(
        rech["amount_inr"], errors="coerce"
    )

    negative = rech["amount_inr"] < 0
    print("Negative amounts flagged:", int(negative.sum()))
    print("Missing/non-numeric amounts retained:",
          int(rech["amount_inr"].isna().sum()))

    # Parse dates without inventing replacement dates.
    rech["recharge_date"] = pd.to_datetime(
        rech["recharge_date"], errors="coerce"
    )

    print("Clean recharge rows:", len(rech))
    print("Successful recharge revenue:",
          rech.loc[rech["status"] == "success",
                   "amount_inr"].sum())

    return rech
