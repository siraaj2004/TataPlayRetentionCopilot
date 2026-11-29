"""Part C — Segments, Spend Model and Revenue at Risk.

Reads data/clean/subscribers.csv (Part A) and outputs/test_scores.csv
(Part B churn probabilities for the 480 test subscribers).

Run from the repository root:
    python -m src.part_c_segmentation
    python run_project.py --part c

Outputs:
  outputs/silhouette_by_k.csv   K, inertia, silhouette (K=2..8)
  outputs/segments.csv          one row per subscriber (2,400):
                                subscriber_id, segment_id, segment_name
  outputs/retention_priority.csv  top 15 test subscribers by revenue
                                at risk (brief task 4 columns)

The spend model (Ridge/Lasso) is fitted inside this run; the best
Ridge pipeline is what the priority list uses for
predicted_next_recharge_inr.
"""
from pathlib import Path

import pandas as pd

from .clustering import CHOSEN_K, assign_new_subscriber, run_kmeans_sweep
from .revenue_at_risk import build_retention_priority
from .segment_profiling import build_segments_file, name_segments, profile_segments
from .spend_prediction import (
    correlation_pairs,
    fit_spend_models,
    stability_experiment,
)

ROOT = Path(__file__).resolve().parents[2]


def run_part_c():
    """Run the whole of Part C, in order: cluster, profile, spend, rank."""
    subs = pd.read_csv(ROOT / "data" / "clean" / "subscribers.csv")
    scores = pd.read_csv(ROOT / "outputs" / "test_scores.csv")
    assert len(subs) == 2400, len(subs)
    assert len(scores) == 480, len(scores)

    # ---------------------------------------------------------- 1 K-means
    sweep, labels_by_k, models, scaler = run_kmeans_sweep(subs)
    kmeans = models[CHOSEN_K]
    subs["segment_id"] = labels_by_k[CHOSEN_K]
    print("=== 1 K-MEANS SWEEP (3 features) ===")
    print(sweep.to_string(index=False))
    print(f"Chosen K = {CHOSEN_K} (from {{3, 4, 5}}; see README for the "
          "elbow / silhouette / interpretability reasoning).")

    # ---------------------------------------------------------- 2 profile
    profile = profile_segments(subs)
    names = name_segments(profile)
    segments_file = build_segments_file(subs, names)
    print("\n=== 2 SEGMENT PROFILES ===")
    print(profile.to_string(index=False))
    print(f"Names: {names}")
    nearest, dists, scaled_row, predicted = assign_new_subscriber(
        scaler, kmeans, tenure=4, hours=15, monthly=520)
    print("\nNew subscriber (tenure 4 months, 15 hrs/week, INR 520):")
    print(f"  scaled row: {[round(float(v), 3) for v in scaled_row[0]]}")
    print(f"  distances to centroids: {[round(float(d), 3) for d in dists]}")
    print(f"  nearest centroid: segment {nearest} "
          f"({names[nearest]}), distance {float(dists[nearest]):.3f}; "
          f"kmeans.predict agrees: {predicted}")

    # ---------------------------------------------------------- 3 spend
    corr, pairs = correlation_pairs(subs)
    print("\n=== 3a CORRELATION (pairs with |r| > 0.9) ===")
    print(corr.round(3).to_string())
    for a, b, r in pairs:
        print(f"  {a} - {b}: {r}")
    spend = fit_spend_models(subs)
    print(f"\n=== 3b SPEND MODEL (churned=0; "
          f"train {spend['n_train']}, test {spend['n_test']}) ===")
    for name, res in spend["results"].items():
        print(f"  {name}: {res}")
    print(f"  Lasso zero coefficients: {spend['lasso_zero_features']}")
    stability = stability_experiment(spend["X_train"], spend["y_train"])
    print("\n=== 3d STABILITY (hours_watched_per_week coefficient, "
          "population std across 5 x 80% subsamples) ===")
    for label, res in stability.items():
        print(f"  {label}: coefs {res['coefs']}, std (ddof=0) "
              f"{res['std_ddof0']}, std (ddof=1) {res['std_ddof1']}")

    # ---------------------------------------------------------- 4 priority
    priority = build_retention_priority(
        scores, subs, segments_file, spend["pipelines"]["Ridge"])
    print("\n=== 4 RETENTION PRIORITY (top 15 by revenue at risk) ===")
    print(priority.to_string(index=False))
    print(f"  sum of revenue at risk (top 15): "
          f"INR {float(priority['revenue_at_risk_inr'].sum()):,.2f}; "
          f"actually churned: {int(priority['churned'].sum())} of 15")

    out = ROOT / "outputs"
    sweep.to_csv(out / "silhouette_by_k.csv", index=False)
    segments_file.to_csv(out / "segments.csv", index=False)
    priority.to_csv(out / "retention_priority.csv", index=False)
    print(f"\nWrote {out / 'segments.csv'} ({len(segments_file)} rows) and "
          f"{out / 'retention_priority.csv'} ({len(priority)} rows).")


__all__ = ["run_part_c"]
