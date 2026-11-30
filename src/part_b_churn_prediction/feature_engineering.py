"""Shared feature building for the Tata Play Capstone.

Used by Part B (src/part_b_churn_prediction) and later by Part D (copilot.py), so both
re-score a subscriber from exactly the same features.

Builds, from the clean Part A tables, the three recharge features as of
2026-03-31 (the end of the observation window):
  n_success_6m -- number of successful recharges
  n_failed_6m  -- number of failed recharges
  recency_days -- days from 2026-03-31 to the last successful recharge
                  (missing / NaN if there is none; 76 subscribers)

The twelve numeric features and the four categorical features are fixed
by the Part B brief. The two leakage columns -- closure_request_logged
(known only while a subscriber is leaving) and next_cycle_recharge_inr
(known only after the next cycle) -- are NEVER features here.
"""
import pandas as pd

SNAP = pd.Timestamp("2026-03-31")
# Start of the last six months before SNAP. The generated data only
# spans Oct 2025–Mar 2026 (earliest recharge 2025-10-01), so this
# filter is numerically a no-op on this data — but the window must
# be explicit in the code, not implied by the data: n_success_6m /
# n_failed_6m must be six-month counts, not all-time counts.
SIX_MONTHS_START = pd.Timestamp("2025-10-01")

NUMERIC_FEATURES = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days",
]
CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
LEAKAGE_COLUMNS = ["closure_request_logged", "next_cycle_recharge_inr"]
TARGET = "churned"


def build_recharge_features(recharges):
    """Aggregate clean recharges per subscriber as of SNAP.

    Only recharges in the last six months (recharge_date >=
    2025-10-01) are counted, so n_success_6m / n_failed_6m are
    six-month counts. Returns a frame indexed by subscriber_id with
    n_success_6m, n_failed_6m and recency_days. Subscribers with no
    recharge rows are absent here; the caller fills their counts
    with 0.
    """
    rech = recharges.copy()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
    rech = rech[rech["recharge_date"] >= SIX_MONTHS_START]
    success = rech[rech["status"] == "success"]
    failed = rech[rech["status"] == "failed"]

    agg = pd.DataFrame({
        "n_success_6m": success.groupby("subscriber_id").size(),
        "n_failed_6m": failed.groupby("subscriber_id").size(),
        "last_success": success.groupby("subscriber_id")["recharge_date"].max(),
    })
    agg["recency_days"] = (SNAP - agg["last_success"]).dt.days
    return agg.drop(columns=["last_success"])


def build_modelling_table(subscribers, recharges):
    """Join the recharge features onto the clean subscribers table.

    Returns X (features only, in NUMERIC + CATEGORICAL order), y (the
    churn label), and subscriber_ids (kept alongside, never a feature).
    """
    subs = subscribers.copy()
    agg = build_recharge_features(recharges)
    subs = subs.merge(agg, left_on="subscriber_id", right_index=True, how="left")
    subs["n_success_6m"] = subs["n_success_6m"].fillna(0).astype(int)
    subs["n_failed_6m"] = subs["n_failed_6m"].fillna(0).astype(int)
    # recency_days stays NaN where there is no successful recharge (76 subs)
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = subs[features].copy()
    y = subs[TARGET].astype(int).copy()
    return X, y, subs["subscriber_id"].copy()
