"""Part A — clean subscribers and recharges in pandas.

No missing value is filled in this Part — imputation belongs inside
the Part B pipeline, after the split, so that no test row can
influence it.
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
AUTO_MAP = {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"}


def clean_subscribers(subs_raw):
    """Remove exact duplicates, standardise city / auto_renew, and turn
    ages outside 10-100 into missing values. Returns the clean frame."""
    subs = subs_raw.drop_duplicates().reset_index(drop=True)
    print(f"\nsubscribers after dropping exact duplicates: {len(subs)}")
    subs["city"] = subs["city"].astype(str).str.strip().str.lower().map(CITY_MAP)
    assert subs["city"].isna().sum() == 0, "unmapped city value"
    assert sorted(subs["city"].unique()) == ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai", "Pune"]
    subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(AUTO_MAP)
    assert set(subs["auto_renew"].unique()) == {"Yes", "No"}
    n_bad_age = int(((subs["age"] < 10) | (subs["age"] > 100)).sum())
    subs.loc[(subs["age"] < 10) | (subs["age"] > 100), "age"] = np.nan
    print(f"age values outside 10-100 turned to missing: {n_bad_age}")
    print("clean city counts:")
    print(subs["city"].value_counts().to_string())
    print("clean auto_renew counts:")
    print(subs["auto_renew"].value_counts().to_string())
    print(f"missing age after cleaning: {int(subs['age'].isna().sum())}")
    print(f"missing payment_mode after cleaning: {int(subs['payment_mode'].isna().sum())}")
    print(f"churned: {int(subs['churned'].sum())} of {len(subs)} "
          f"({subs['churned'].mean() * 100:.2f}%)")
    return subs


def clean_recharges(rech_raw, subs):
    """Remove exact duplicates and orphan rows, lower-case status,
    rebuild non-numeric amounts from monthly_recharge_inr, and parse
    recharge_date. Returns the clean frame."""
    rech = rech_raw.drop_duplicates().reset_index(drop=True)
    print(f"\nrecharges after dropping exact duplicates: {len(rech)}")
    valid_ids = set(subs["subscriber_id"])
    n_orphan = int((~rech["subscriber_id"].isin(valid_ids)).sum())
    rech = rech[rech["subscriber_id"].isin(valid_ids)].reset_index(drop=True)
    print(f"orphan rows removed: {n_orphan}; recharges remaining: {len(rech)}")
    rech["status"] = rech["status"].astype(str).str.strip().str.lower()
    print("clean status counts:")
    print(rech["status"].value_counts().to_string())
    monthly = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    amount_num = pd.to_numeric(rech["amount_inr"], errors="coerce")
    n_negative = int((amount_num < 0).sum())
    # Negative amounts are flagged and counted, never silently
    # median-filled or dropped: there are none in the generated data,
    # and changing them would change the clean row counts and the
    # Part A revenue totals. The count is reported in
    # outputs/validation_report.csv.
    print(f"negative recharge amounts flagged: {n_negative}")
    n_rebuilt = int(amount_num.isna().sum())
    rech["amount_inr"] = amount_num.fillna(rech["subscriber_id"].map(monthly)).astype(int)
    print(f"amounts rebuilt from monthly_recharge_inr: {n_rebuilt}")
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.date
    total_success = int(rech.loc[rech["status"] == "success", "amount_inr"].sum())
    print(f"total successful recharge amount: INR {total_success:,}")
    return rech
