
import pandas as pd
from pathlib import Path


def clean_data():

    raw = Path("data/raw")
    output = Path("data/clean")
    output.mkdir(parents=True, exist_ok=True)

    s = pd.read_csv(raw / "subscribers.csv")
    r = pd.read_csv(raw / "recharges.csv")
    p = pd.read_csv(raw / "plans.csv")

    # Remove duplicate records
    s = s.drop_duplicates()
    r = r.drop_duplicates()
    p = p.drop_duplicates()

    # Normalize city
    if "city" in s.columns:
        s["city"] = (
            s["city"].astype("string").str.strip().str.title()
        )

    # Normalize auto-renew
    if "auto_renew" in s.columns:
        s["auto_renew"] = (
            s["auto_renew"].astype("string").str.strip().str.lower()
        )

    # Invalid ages remain missing
    if "age" in s.columns:
        s["age"] = pd.to_numeric(s["age"], errors="coerce")
        s.loc[~s["age"].between(0, 120), "age"] = pd.NA

    # Recharge amounts
    if "recharge_amount" in r.columns:

        r["recharge_amount"] = pd.to_numeric(
            r["recharge_amount"], errors="coerce"
        )

        r["invalid_recharge_amount"] = (
            r["recharge_amount"] < 0
        )

        if r["recharge_amount"].isna().any():
            raise ValueError("Missing recharge amounts found.")

        if (r["recharge_amount"] % 1 != 0).any():
            raise ValueError("Non-integer recharge amounts found.")

        r["recharge_amount"] = r["recharge_amount"].astype("int64")

        print("Negative amounts:", r["invalid_recharge_amount"].sum())

    s.to_csv(output / "subscribers.csv", index=False)
    r.to_csv(output / "recharges.csv", index=False)
    p.to_csv(output / "plans.csv", index=False)

    return s, r, p
