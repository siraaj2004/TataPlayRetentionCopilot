
"""Part C — revenue at risk (brief task 4)."""

import numpy as np
import pandas as pd

from .spend_prediction import SPEND_FEATURES

OUTPUT_COLUMNS = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned",
]


def build_retention_priority(scores, subs, segments_file, ridge_pipeline):
    """Predict next recharge and return the 15 highest-risk subscribers."""

    # 1. Validate input data
    assert len(scores) == 480, "Expected 480 Part B test subscribers"
    assert scores["subscriber_id"].is_unique
    assert subs["subscriber_id"].is_unique
    assert segments_file["subscriber_id"].is_unique

    assert {"subscriber_id", "churn_probability", "churned"}.issubset(
        scores.columns
    )
    assert all(c in subs.columns for c in SPEND_FEATURES)
    assert {"subscriber_id", "segment_name"}.issubset(
        segments_file.columns
    )

    assert scores["churn_probability"].between(0, 1).all()
    assert scores["churned"].isin([0, 1]).all()

    # 2. Merge all 480 test subscribers with spend features
    test = scores.merge(
        subs[["subscriber_id"] + SPEND_FEATURES],
        on="subscriber_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    assert (test["_merge"] == "both").all()
    test = test.drop(columns="_merge")

    assert test[SPEND_FEATURES].notna().all().all()

    # 3. Predict next-cycle recharge using the fitted Ridge pipeline
    predictions = ridge_pipeline.predict(test[SPEND_FEATURES])

    assert len(predictions) == 480
    assert np.isfinite(predictions).all()

    test["predicted_next_recharge_inr"] = predictions

    # 4. Calculate revenue at risk
    test["revenue_at_risk_inr"] = (
        test["churn_probability"]
        * test["predicted_next_recharge_inr"]
    )

    # 5. Add segment names
    test = test.merge(
        segments_file[["subscriber_id", "segment_name"]],
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )

    assert test["segment_name"].notna().all()
    assert len(test) == 480

    # 6. Select top 15 by revenue at risk
    top = (
        test.sort_values(
            ["revenue_at_risk_inr", "subscriber_id"],
            ascending=[False, True],
            kind="mergesort",
        )
        .head(15)
        .copy()
    )

    top = top[OUTPUT_COLUMNS].reset_index(drop=True)

    # 7. Round only money columns
    top["predicted_next_recharge_inr"] = (
        top["predicted_next_recharge_inr"].round(2)
    )
    top["revenue_at_risk_inr"] = (
        top["revenue_at_risk_inr"].round(2)
    )

    # 8. Final validation
    assert len(top) == 15
    assert top["subscriber_id"].is_unique
    assert top["segment_name"].notna().all()
    assert top["churn_probability"].between(0, 1).all()
    assert np.isfinite(
        top[[
            "predicted_next_recharge_inr",
            "revenue_at_risk_inr",
        ]].to_numpy()
    ).all()

    assert top["revenue_at_risk_inr"].is_monotonic_decreasing

    return top
