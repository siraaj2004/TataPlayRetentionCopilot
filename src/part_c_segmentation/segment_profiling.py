"""Part C — profile, name and assign segments (brief task 2).

For the chosen K, each segment's size and its mean tenure, weekly
hours, monthly recharge and churn rate (the label is used only to
describe segments, never to build them). Cluster numbers are only
labels with no order.

Names are assigned from the profile: Premium is the segment with the
highest mean monthly recharge; At-Risk is the segment with the
highest churn rate. The other segments get descriptive business names.
"""
import pandas as pd

# Descriptive names for the non-flagged segments of the K=4 solution.
SEGMENT_NAMES_K4 = {
    0: "Light Budget Viewers",
    1: "Steady Mid-Tier Viewers",
    2: "Premium Heavy Viewers",
    3: "New At-Risk Viewers",
}


def profile_segments(subs):
    """Profile the segments in subs['segment_id'].

    Returns a frame with segment_id, n, mean_tenure_months,
    mean_hours_per_week, mean_monthly_recharge_inr and churn_rate.
    """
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
    return profile.round(2)


def name_segments(profile):
    """Return {segment_id: segment_name} for the profile.

    Premium = highest mean monthly recharge; At-Risk = highest churn
    rate. For the K=4 solution the remaining names come from
    SEGMENT_NAMES_K4; for any other K the non-flagged segments get a
    generic descriptive name.
    """
    premium_id = int(profile.loc[
        profile["mean_monthly_recharge_inr"].idxmax(), "segment_id"])
    at_risk_id = int(profile.loc[profile["churn_rate"].idxmax(), "segment_id"])
    names = {}
    for sid in profile["segment_id"]:
        sid = int(sid)
        if sid == premium_id:
            names[sid] = "Premium Heavy Viewers"
        elif sid == at_risk_id:
            names[sid] = "New At-Risk Viewers"
        else:
            names[sid] = SEGMENT_NAMES_K4.get(sid, f"Segment {sid}")
    return names


def build_segments_file(subs, names):
    """Return the per-subscriber segments frame: subscriber_id,
    segment_id, segment_name for all 2,400 subscribers."""
    out = subs[["subscriber_id", "segment_id"]].copy()
    out["segment_name"] = out["segment_id"].map(names)
    return out.sort_values("subscriber_id").reset_index(drop=True)
