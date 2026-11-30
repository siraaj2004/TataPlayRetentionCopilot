"""Part B — Churn Prediction You Can Trust.

Reads data/clean/subscribers.csv and data/clean/recharges.csv (Part A),
builds the modelling table with the shared feature builder, and runs
every Part B task in the brief, in order:

  1 framing + class balance
  2 modelling table, 1440/480/480 split, leakage experiment
  3 preprocessing without leakage (fit on train only)
  4 baseline, logistic regression, decision tree, random forest,
    decision-tree max_depth sweep 1-10
  5 GridSearchCV tuning (StratifiedKFold 5, scoring f1, train only)
  6 cost-based threshold on validation, then ONE evaluation on test
  7 feature importance / coefficients, save + reload the selected
    model, write outputs/test_scores.csv and
    outputs/model_comparison.csv (tuned params, validation
    threshold/cost and test results for both tuned models)

Run from the repository root:
    python -m src.part_b_churn_prediction
    python run_project.py --part b
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from .evaluate_model import explain_and_save
from .feature_engineering import (
    NUMERIC_FEATURES,
    build_modelling_table,
)
from .hyperparameter_tuning import tune_models
from .leakage_experiment import run_leakage_experiment
from .preprocessing import make_preprocessor
from .threshold_optimization import (
    COST_FN,
    COST_FP,
    choose_thresholds,
    evaluate_on_test,
)
from .train_models import run_simple_models

SNAP = pd.Timestamp("2026-03-31")


def run_part_b():
    """Run the whole of Part B, in order."""
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    X, y, ids = build_modelling_table(subs, rech)

    # ---------------------------------------------------------- 1 framing
    print("=== 1 FRAMING ===")
    print("Decision: which subscribers will cancel in April 2026, so the "
          "retention desk can act before they leave.")
    print("Who acts: the retention desk -- it offers a retention deal to "
          "flagged subscribers and does nothing different for the rest.")
    print("Target column: churned (1 = cancelled in April 2026, 0 = stayed).")
    print("Target type: category (binary 0/1), not a number to predict.")
    print(f"Cost of a wrong prediction: missed churner INR {COST_FN} "
          f"(lost revenue); needless offer INR {COST_FP}.")
    print(f"Class balance: {int(y.sum())} of {len(y)} churned "
          f"({y.mean() * 100:.2f}%), {int((y == 0).sum())} stayed.")
    print(f"recency_days missing: {int(X['recency_days'].isna().sum())} "
          "(subscribers with no successful recharge)")

    # ---------------------------------------------------------- 2 split
    X_rest, X_test, y_rest, y_test, ids_rest, ids_test = train_test_split(
        X, y, ids, test_size=0.2, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val, ids_train, ids_val = train_test_split(
        X_rest, y_rest, ids_rest, test_size=0.25, stratify=y_rest, random_state=42)
    print("\n=== 2 SPLIT ===")
    print("Train is for fitting models and tuning. Validation is for "
          "comparing models and choosing the alert threshold. Test is "
          "used only once, at the very end, to evaluate the chosen model.")
    for name, yy in [("train", y_train), ("validation", y_val), ("test", y_test)]:
        print(f"{name}: {len(yy)} rows, {int(yy.sum())} churners")
    assert (len(y_train), len(y_val), len(y_test)) == (1440, 480, 480)
    assert (int(y_train.sum()), int(y_val.sum()), int(y_test.sum())) == (308, 103, 103)

    run_leakage_experiment(X_train, X_val, y_train, y_val, subs, ids_train, ids_val, make_preprocessor)

    # ---------------------------------------------------------- 3 preprocess
    print("\n=== 3 PREPROCESSING (fit on train only) ===")
    preprocessor = make_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)
    names = list(preprocessor.get_feature_names_out())
    print(f"Output columns: {len(names)}")
    print(f"No missing values remain after transform: "
          f"{not np.isnan(np.asarray(X_train_t)).any()}")
    num_pipe = preprocessor.named_transformers_["num"]
    median_age = float(num_pipe.named_steps["imputer"].statistics_[NUMERIC_FEATURES.index("age")])
    scaler_mean_tenure = float(num_pipe.named_steps["scaler"].mean_[NUMERIC_FEATURES.index("tenure_months")])
    print(f"Median age learned by the imputer: {median_age:.1f}")
    print(f"Scaler mean tenure_months: {scaler_mean_tenure:.2f} vs "
          f"full-data mean {X['tenure_months'].mean():.2f}. They differ "
          "because the scaler was fitted on the training rows only, "
          "whose mean is not the full-data mean.")

    run_simple_models(X_train, y_train, X_val, y_val, make_preprocessor)
    lr_grid, rf_grid = tune_models(X_train, y_train, make_preprocessor)
    chosen, selected_label = choose_thresholds(lr_grid, rf_grid, X_val, y_val)
    test_results, no_action = evaluate_on_test(chosen, X_test, y_test,
                                               selected_label)
    explain_and_save(chosen, selected_label, test_results, no_action, X_test, y_test, ids_test)

    # Model comparison (added 2026-11-30, second audit): the
    # validation/test comparison of the two tuned models was
    # previously printed only. Writing it to
    # outputs/model_comparison.csv changes no number — it records
    # the tuned parameters, best CV F1, cheapest validation
    # threshold/cost and the once-only test result per model.
    grids = {"LogisticRegression": lr_grid, "RandomForest": rf_grid}
    comp_rows = []
    for label, (model, thr, val_cost) in chosen.items():
        proba, pred, test_cost = test_results[label]
        tn, fp, fn, tp = confusion_matrix(
            y_test, pred, labels=[0, 1]).ravel()
        grid = grids[label]
        comp_rows.append({
            "model": label,
            "tuned_best_params": str(grid.best_params_),
            "best_cv_f1": round(float(grid.best_score_), 4),
            "validation_threshold": thr,
            "validation_cost_inr": val_cost,
            "test_tn": int(tn), "test_fp": int(fp),
            "test_fn": int(fn), "test_tp": int(tp),
            "test_precision": round(float(precision_score(
                y_test, pred, zero_division=0)), 3),
            "test_recall": round(float(recall_score(
                y_test, pred, zero_division=0)), 3),
            "test_f1": round(float(f1_score(
                y_test, pred, zero_division=0)), 3),
            "test_cost_inr": int(test_cost),
            "selected": label == selected_label,
        })
    comp = pd.DataFrame(comp_rows)
    comp.to_csv("outputs/model_comparison.csv", index=False)
    print("\nwrote outputs/model_comparison.csv")
    print(comp.to_string(index=False))


__all__ = ["run_part_b"]
