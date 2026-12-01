
"""Part C — profile, name and assign segments (brief task 2)."""

import pandas as pd

PROFILE_COLUMNS = [
    "segment_id",
    "n",
    "mean_tenure_months",
    "mean_hours_per_week",
    "mean_monthly_recharge_inr",
    "churn_rate",
]


def profile_segments(subs):
    """Calculate size, averages and churn rate for every segment."""

    required = [
        "subscriber_id",
        "segment_id",
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr",
        "churned",
    ]

    assert all(c in subs.columns for c in required)
    assert subs["subscriber_id"].is_unique
    assert subs["segment_id"].notna().all()

    profile = (
        subs.groupby("segment_id")
        .agg(
            n=("subscriber_id", "size"),
            mean_tenure_months=("tenure_months", "mean"),
            mean_hours_per_week=("hours_watched_per_week", "mean"),
            mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
        .reset_index()
    )

    assert len(profile) == subs["segment_id"].nunique()
    assert profile["n"].sum() == len(subs)
    assert profile.notna().all().all()

    return profile.round(2)


def name_segments(profile):
    """Assign names from segment characteristics, never cluster IDs."""

    assert len(profile) == 4, "Expected exactly four segments"
    assert profile["segment_id"].is_unique

    # Highest recharge = Premium
    premium_id = profile.loc[
        profile["mean_monthly_recharge_inr"].idxmax(), "segment_id"
    ]

    # Highest churn = At-Risk
    at_risk_id = profile.loc[
        profile["churn_rate"].idxmax(), "segment_id"
    ]

    assert premium_id != at_risk_id, (
        "Premium and At-Risk must be distinct under the four-role naming rule"
    )

    remaining = profile[
        ~profile["segment_id"].isin([premium_id, at_risk_id])
    ].sort_values("mean_hours_per_week")

    assert len(remaining) == 2

    names = {
        premium_id: "Premium Heavy Viewers",
        at_risk_id: "New At-Risk Viewers",
        remaining.iloc[0]["segment_id"]: "Light Budget Viewers",
        remaining.iloc[1]["segment_id"]: "Steady Mid-Tier Viewers",
    }

    assert len(names) == 4
    assert len(set(names.values())) == 4

    return names


def build_segments_file(subs, names):
    """Create subscriber_id, segment_id and segment_name."""

    out = subs[["subscriber_id", "segment_id"]].copy()

    out["segment_name"] = out["segment_id"].map(names)

    out = out.sort_values("subscriber_id").reset_index(drop=True)

    assert len(out) == 2400
    assert out["subscriber_id"].is_unique
    assert out["segment_name"].notna().all()
    assert set(out["segment_id"]) == set(names)

    return out
