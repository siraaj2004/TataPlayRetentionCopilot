"""Part C — collinearity and a spend model with Ridge and Lasso
(brief task 3).

(a) Correlation matrix of hours_watched_per_week, hd_hours_per_week,
sports_hours_per_week and channels_watched; pairs with |r| > 0.9.
(b) Using only subscribers with churned = 0, predict
next_cycle_recharge_inr from monthly_recharge_inr, tenure_months,
hours_watched_per_week, hd_hours_per_week, sports_hours_per_week,
channels_watched and support_calls_90d. Split train_test_split
(test_size=0.2, random_state=42). Three pipelines, each
StandardScaler then the model: LinearRegression, Ridge and
Lasso(max_iter=10000); each regularised model's alpha chosen with
GridSearchCV(cv=5, scoring="r2") over
{0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100} on the training rows.
(c) Lasso zero coefficients.
(d) Stability: five random 80% subsamples of the training rows,
refit StandardScaler + LinearRegression and StandardScaler +
Ridge(alpha=30), report the population standard deviation (np.std,
ddof=0) across the five fits of the coefficient of
hours_watched_per_week on standardised data.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CORR_COLUMNS = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def correlation_pairs(subs, threshold=0.9):
    """Return (correlation matrix, list of (col_a, col_b, r) with
    |r| > threshold)."""
    corr = subs[CORR_COLUMNS].corr()
    pairs = []
    for i, a in enumerate(CORR_COLUMNS):
        for b in CORR_COLUMNS[i + 1:]:
            r = float(corr.loc[a, b])
            if abs(r) > threshold:
                pairs.append((a, b, round(r, 3)))
    pairs.sort(key=lambda t: -abs(t[2]))
    return corr, pairs


def fit_spend_models(subs):
    """Fit the three spend pipelines. Returns a dict with the split,
    the fitted pipelines, the per-model results and the best Ridge
    pipeline (used for the revenue-at-risk list)."""
    # Assumption (explicit, README C.3(b)): fit only on subscribers
    # who stayed (churned = 0), because next-cycle spend is only
    # observed for them — a subscriber who left has no next-cycle
    # recharge to learn from. The fitted model is still applied to
    # every test subscriber in C.4, including those who left, to
    # price their revenue at risk. Rows with a missing target are
    # dropped, never filled.
    stayed = subs[subs["churned"] == 0].dropna(subset=["next_cycle_recharge_inr"])
    X = stayed[SPEND_FEATURES]
    y = stayed["next_cycle_recharge_inr"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    results = {}
    pipelines = {}
    for name, model, grid in [
        ("LinearRegression", LinearRegression(), None),
        ("Ridge", Ridge(), {"model__alpha": ALPHAS}),
        ("Lasso", Lasso(max_iter=10000), {"model__alpha": ALPHAS}),
    ]:
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        best_alpha, cv_r2 = None, None
        if grid:
            search = GridSearchCV(pipe, grid, cv=5, scoring="r2")
            search.fit(X_train, y_train)
            pipe = search.best_estimator_
            best_alpha = search.best_params_["model__alpha"]
            cv_r2 = float(search.best_score_)
        else:
            pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = {
            "best_alpha": best_alpha,
            "cv_r2": None if cv_r2 is None else round(cv_r2, 4),
            "test_r2": round(float(r2_score(y_test, pred)), 4),
            "test_mae": round(float(mean_absolute_error(y_test, pred)), 2),
            "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
        }
        pipelines[name] = pipe
    lasso_coef = pipelines["Lasso"].named_steps["model"].coef_
    zero_features = [f for f, c in zip(SPEND_FEATURES, lasso_coef) if c == 0.0]
    return {
        "n_train": len(X_train),
        "n_test": len(X_test),
        "results": results,
        "pipelines": pipelines,
        "lasso_zero_features": zero_features,
        "X_train": X_train,
        "y_train": y_train,
    }


def stability_experiment(X_train, y_train):
    """Five 80% subsamples (random_state 0..4): refit LinearRegression
    and Ridge(alpha=30) pipelines; return the population std (ddof=0)
    of the hours_watched_per_week coefficient for each."""
    out = {}
    idx = SPEND_FEATURES.index("hours_watched_per_week")
    for label, model in [
        ("LinearRegression", LinearRegression()),
        ("Ridge(alpha=30)", Ridge(alpha=30)),
    ]:
        coefs = []
        for k in range(5):
            sample = X_train.sample(frac=0.8, random_state=k)
            pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
            pipe.fit(sample, y_train.loc[sample.index])
            coefs.append(float(pipe.named_steps["model"].coef_[idx]))
        out[label] = {
            "coefs": [round(c, 2) for c in coefs],
            "std_ddof0": round(float(np.std(coefs, ddof=0)), 4),
            "std_ddof1": round(float(np.std(coefs, ddof=1)), 4),
        }
    return out
