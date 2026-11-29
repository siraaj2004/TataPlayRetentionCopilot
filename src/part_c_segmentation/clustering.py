"""Part C — cluster with K-means (K=2..8).

Brief task 1: use exactly the three columns tenure_months,
hours_watched_per_week and monthly_recharge_inr of all 2,400 clean
subscribers, standardised with StandardScaler. For every K from 2 to 8
fit KMeans(n_clusters=K, n_init=10, random_state=42) and record the
inertia and the silhouette score. The final K is chosen from {3, 4, 5}
using the elbow, the silhouette scores and business interpretability.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]
CHOSEN_K = 4


def run_kmeans_sweep(subs):
    """Fit KMeans for K=2..8 on the scaled 3 features.

    Returns (sweep_df, labels_by_k, models_by_k, scaler).
    sweep_df has columns k, inertia, silhouette.
    """
    assert subs[CLUSTER_FEATURES].isna().sum().sum() == 0, "unexpected NaNs"
    scaler = StandardScaler()
    X = scaler.fit_transform(subs[CLUSTER_FEATURES])
    rows, labels_by_k, models = [], {}, {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        labels_by_k[k] = km.labels_
        models[k] = km
        rows.append({
            "k": k,
            "inertia": round(float(km.inertia_), 1),
            "silhouette": round(float(silhouette_score(X, km.labels_)), 4),
        })
    return pd.DataFrame(rows), labels_by_k, models, scaler


def assign_new_subscriber(scaler, kmeans, tenure, hours, monthly):
    """Assign one new subscriber by hand: scale it, compute the
    Euclidean distance to every centroid, take the nearest.

    Returns (nearest_cluster, distances, scaled_row, predicted_label)
    where predicted_label is kmeans.predict for confirmation.
    """
    row = np.array([[tenure, hours, monthly]], dtype=float)
    scaled = scaler.transform(row)
    distances = np.sqrt(((kmeans.cluster_centers_ - scaled) ** 2).sum(axis=1))
    nearest = int(np.argmin(distances))
    predicted = int(kmeans.predict(scaled)[0])
    assert nearest == predicted, "hand assignment disagrees with predict"
    return nearest, distances, scaled, predicted
