"""Part B — choose the alert threshold by cost, then evaluate once
on the test set.

Cost of a threshold: 1200 x missed churners + 300 x needless offers.
Thresholds 0.10 to 0.90 in steps of 0.05, chosen on validation only.
"""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

COST_FN = 1200  # missed churner: lost revenue
COST_FP = 300   # needless retention offer


def threshold_cost(y_true, proba, threshold):
    """Cost of one threshold: 1200 x missed churners + 300 x needless offers."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return int(COST_FN * fn + COST_FP * fp), (int(tn), int(fp), int(fn), int(tp))


def choose_thresholds(lr_grid, rf_grid, X_val, y_val):
    """Cheapest validation threshold per tuned model. Returns
    {label: (model, threshold, validation_cost)}."""
    print("\n=== 6 THRESHOLD BY COST (validation), THEN TEST ONCE ===")
    thresholds = [round(t, 2) for t in np.arange(0.10, 0.91, 0.05)]
    chosen = {}
    for label, model in [("RandomForest", rf_grid.best_estimator_),
                         ("LogisticRegression", lr_grid.best_estimator_)]:
        val_proba = model.predict_proba(X_val)[:, 1]
        costs = [(threshold_cost(y_val, val_proba, t)[0], t) for t in thresholds]
        best_cost, best_t = min(costs)
        chosen[label] = (model, best_t, best_cost)
        print(f"{label}: cheapest validation threshold {best_t:.2f}, "
              f"validation cost INR {best_cost:,}")
    # Select on validation cost, NOT on the test result.
    selected_label = min(chosen, key=lambda k: chosen[k][2])
    print(f"Selected model (lowest validation cost): {selected_label}")
    return chosen, selected_label


def evaluate_on_test(chosen, X_test, y_test, selected_label=None):
    """Apply each model with its chosen threshold to the test set once.
    Returns {label: (proba, pred, cost)} and prints the comparison."""
    print("\nTest-set results (test used only now, once):")
    test_results = {}
    for label, (model, thr, _) in chosen.items():
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        cost = int(COST_FN * fn + COST_FP * fp)
        test_results[label] = (proba, pred, cost)
        print(f"{label} (threshold {thr:.2f}): TN {tn} / FP {fp} / FN {fn} / "
              f"TP {tp}, precision "
              f"{precision_score(y_test, pred, zero_division=0):.3f}, recall "
              f"{recall_score(y_test, pred, zero_division=0):.3f}, F1 "
              f"{f1_score(y_test, pred, zero_division=0):.3f}, "
              f"total cost INR {cost:,}")
    no_action = int(COST_FN * int(y_test.sum()))
    offer_all = int(COST_FP * int((y_test == 0).sum()))
    print(f"No action: INR {no_action:,} | Offer everybody: INR {offer_all:,}")
    # Selection justification, naming the model actually selected on
    # validation cost (fixed 2026-11-30, third audit: this text used
    # to hardcode "the random forest", which would have lied if the
    # validation costs ever flipped the selection).
    if selected_label is not None:
        print(f"Selection justification: {selected_label} was chosen on "
              "its lower validation cost, not on its test score.")
        if selected_label == "RandomForest":
            print("It also catches more churners than a single rule "
                  "would, and its feature importances give the "
                  "retention desk a plain-language reason for each "
                  "flag (support calls, recency, tenure). Logistic "
                  "regression is easier to explain coefficient by "
                  "coefficient, but on validation it cost more, so "
                  "the forest is the better-value alert system here.")
        else:
            print("Logistic regression is easier to explain "
                  "coefficient by coefficient, and on validation it "
                  "cost less, so it is the better-value alert system "
                  "here.")
    return test_results, no_action
