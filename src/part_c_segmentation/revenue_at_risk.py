"""Part C — revenue at risk (brief task 4).

For the 480 test subscribers of Part B, predict next-cycle recharge
with the best Ridge pipeline (for every test subscriber, including
those who left) and compute revenue_at_risk_inr =
churn_probability x predicted_next_recharge_inr. Write the 15
subscribers with the highest revenue at risk to
outputs/retention_priority.csv with columns subscriber_id,
churn_probability, predicted_next_recharge_inr, revenue_at_risk_inr,
segment_name, churned.
"""
import pandas as pd

from .spend_prediction import SPEND_FEATURES


def build_retention_priority(scores, subs, segments_file, ridge_pipeline):
    """Return the top-15 retention-priority frame in the brief's
    exact columns. subs is the clean subscribers table (it carries
    the spend-model features); segments_file carries segment_name."""
    test = scores.merge(
        subs[["subscriber_id"] + SPEND_FEATURES], on="subscriber_id", how="left")
    assert test[SPEND_FEATURES].isna().sum().sum() == 0
    test["predicted_next_recharge_inr"] = ridge_pipeline.predict(
        test[SPEND_FEATURES])
    test["revenue_at_risk_inr"] = (
        test["churn_probability"] * test["predicted_next_recharge_inr"])
    test = test.merge(
        segments_file[["subscriber_id", "segment_name"]],
        on="subscriber_id", how="left")
    top = test.sort_values("revenue_at_risk_inr", ascending=False).head(15)
    # Round only the money columns to 2 decimals: churn_probability
    # keeps full precision, because Part D re-scores the subscriber
    # and asserts the filed probability agrees to 4 decimals.
    top = top[[
        "subscriber_id", "churn_probability", "predicted_next_recharge_inr",
        "revenue_at_risk_inr", "segment_name", "churned",
    ]].reset_index(drop=True)
    top["predicted_next_recharge_inr"] = top[
        "predicted_next_recharge_inr"].round(2)
    top["revenue_at_risk_inr"] = top["revenue_at_risk_inr"].round(2)
    return top
