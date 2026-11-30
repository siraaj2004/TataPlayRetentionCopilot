"""Part C — profile, name and assign segments (brief task 2).

For the chosen K, each segment's size and its mean tenure, weekly
hours, monthly recharge and churn rate (the label is used only to
describe segments, never to build them). Cluster numbers are only
labels with no order.

Names are assigned from the profile, never from the cluster id:
Premium is the segment with the highest mean monthly recharge;
At-Risk is the segment with the highest churn rate; of the rest,
the lighter-viewing segment (lowest mean hours per week) is Light
Budget Viewers and the heavier-viewing one is Steady Mid-Tier
Viewers. Cluster ids are arbitrary labels, so keying a name to an
id would attach it to the wrong segment if the ids permuted.
"""
import pandas as pd

def name_segments(profile):
    """Return {segment_id: segment_name} for the profile.

    Premium = highest mean monthly recharge; At-Risk = highest churn
    rate. Of the remaining segments, the lighter-viewing one (lowest
    mean hours per week) is "Light Budget Viewers" and the other is
    "Steady Mid-Tier Viewers"; with more than two remaining segments
    the extras get a generic name. No name is ever keyed to a raw
    cluster id (fixed 2026-11-30, third audit: the two non-flagged
    names used to come from a fixed K=4 id map).
    """
    premium_id = int(profile.loc[
        profile["mean_monthly_recharge_inr"].idxmax(), "segment_id"])
    at_risk_id = int(profile.loc[profile["churn_rate"].idxmax(), "segment_id"])
    names = {}
    remaining = [int(s) for s in profile["segment_id"]
                 if int(s) not in (premium_id, at_risk_id)]
    remaining.sort(key=lambda sid: float(profile.loc[
        profile["segment_id"] == sid, "mean_hours_per_week"].iloc[0]))
    for i, sid in enumerate(remaining):
        if len(remaining) == 2:
            names[sid] = ("Light Budget Viewers" if i == 0
                          else "Steady Mid-Tier Viewers")
        else:
            names[sid] = f"Segment {sid}"
    for sid in profile["segment_id"]:
        sid = int(sid)
        if sid == premium_id:
            names[sid] = "Premium Heavy Viewers"
        elif sid == at_risk_id:
            names[sid] = "New At-Risk Viewers"
    return names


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


def build_segments_file(subs, names):
    """Return the per-subscriber segments frame: subscriber_id,
    segment_id, segment_name for all 2,400 subscribers."""
    out = subs[["subscriber_id", "segment_id"]].copy()
    out["segment_name"] = out["segment_id"].map(names)
    return out.sort_values("subscriber_id").reset_index(drop=True)
