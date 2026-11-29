"""Part B — leakage experiment.

From the data dictionary's "Known when" column, the columns that
would not exist at prediction time are closure_request_logged
(recorded while a subscriber is leaving) and
next_cycle_recharge_inr (known only after the next cycle completes).
A RandomForest is trained once with those two columns added and once
without, and accuracy / churn-class F1 are reported on validation.
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from .feature_engineering import CATEGORICAL_FEATURES, LEAKAGE_COLUMNS, NUMERIC_FEATURES


def run_leakage_experiment(X_train, X_val, y_train, y_val, subs, ids_train, ids_val, make_preprocessor):
    """Run the with/without leakage comparison on the validation set."""
    print("\n=== 2c LEAKAGE EXPERIMENT ===")
    print("Columns that would not exist at prediction time and must not "
          "be features: closure_request_logged (recorded while a "
          "subscriber is leaving) and next_cycle_recharge_inr (known "
          "only after the next cycle completes).")
    leaky_pre = make_preprocessor(
        numeric=NUMERIC_FEATURES + ["next_cycle_recharge_inr"],
        categorical=CATEGORICAL_FEATURES + ["closure_request_logged"])
    # Rebuild the leaky frames explicitly by subscriber id:
    leak_map = subs.set_index("subscriber_id")[LEAKAGE_COLUMNS]
    X_train_leak = X_train.copy()
    X_val_leak = X_val.copy()
    for col in LEAKAGE_COLUMNS:
        X_train_leak[col] = leak_map.loc[ids_train, col].values
        X_val_leak[col] = leak_map.loc[ids_val, col].values
    for label, pre, Xtr, Xva in [
        ("WITH leakage", leaky_pre, X_train_leak, X_val_leak),
        ("WITHOUT leakage", make_preprocessor(), X_train, X_val),
    ]:
        pipe = Pipeline([("preprocessor", pre),
                         ("model", RandomForestClassifier(n_estimators=100, random_state=42))])
        pipe.fit(Xtr, y_train)
        pred = pipe.predict(Xva)
        print(f"{label}: validation accuracy "
              f"{accuracy_score(y_val, pred):.3f}, churn F1 "
              f"{f1_score(y_val, pred, zero_division=0):.3f}")
    print("The leaky score is not a shippable model: at prediction time "
          "those two columns do not exist yet, so the model could never "
          "score a live subscriber that way -- it is memorising the "
          "answer from the future, not learning who is about to leave.")
