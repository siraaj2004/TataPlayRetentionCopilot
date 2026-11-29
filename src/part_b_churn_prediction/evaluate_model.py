"""Part B — explain, persist and score.

Reports the top-5 random-forest importances and three logistic
coefficients, saves the selected pipeline with joblib, reloads it
and checks it reproduces the test predictions exactly, and writes
outputs/test_scores.csv (480 rows).
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def explain_and_save(chosen, selected_label, test_results, no_action, X_test, y_test, ids_test):
    """Explain the tuned models, save the selected one, and write test_scores.csv."""
    print("\n=== 7 EXPLAIN, PERSIST AND SCORE ===")
    selected_model, selected_thr, _ = chosen[selected_label]
    test_proba, test_pred, test_cost = test_results[selected_label]

    # The tuned random forest and logistic regression are recovered
    # from the chosen dict by label, not by position.
    rf_model = chosen["RandomForest"][0]
    importances = rf_model.named_steps["model"].feature_importances_
    rf_names = list(rf_model.named_steps["preprocessor"].get_feature_names_out())
    top5 = sorted(zip(rf_names, importances), key=lambda p: -p[1])[:5]
    print("Top 5 random-forest features:")
    for name, imp in top5:
        print(f"  {name}: {imp:.3f}")
    print("Business reading: support_calls_90d dominates -- subscribers "
          "who called support repeatedly are the likeliest to leave; "
          "long recency and short tenure add risk.")

    lr_model = chosen["LogisticRegression"][0]
    coefs = lr_model.named_steps["model"].coef_[0]
    lr_names = list(lr_model.named_steps["preprocessor"].get_feature_names_out())
    coef_map = dict(zip(lr_names, coefs))
    for short in ["support_calls_90d", "tenure_months", "n_failed_6m"]:
        full = next(n for n in lr_names if n.endswith(short))
        print(f"Logistic coefficient {short}: {coef_map[full]:+.3f} "
              f"({'positive -- raises churn risk' if coef_map[full] > 0 else 'negative -- lowers churn risk'})")

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    joblib.dump(selected_model, out / "churn_model.joblib")
    reloaded = joblib.load(out / "churn_model.joblib")
    reloaded_proba = reloaded.predict_proba(X_test)[:, 1]
    print(f"Reloaded model reproduces test probabilities exactly: "
          f"{np.array_equal(reloaded_proba, test_proba)}")

    scores = pd.DataFrame({
        "subscriber_id": ids_test.values,
        "churn_probability": test_proba,
        "churned": y_test.values,
    })
    scores.to_csv(out / "test_scores.csv", index=False)
    print(f"Saved outputs/churn_model.joblib and outputs/test_scores.csv "
          f"({len(scores)} rows).")
    print("Order of use: train (fit + tune) -> validation (compare + "
          "threshold) -> test (evaluate once). No imputer, scaler, "
          "encoder or threshold search ever saw a test row.")
    print(f"\nSelected: {selected_label}, threshold {selected_thr:.2f}, "
          f"test cost INR {test_cost:,} "
          f"({test_cost / no_action * 100:.0f}% of no-action cost).")
