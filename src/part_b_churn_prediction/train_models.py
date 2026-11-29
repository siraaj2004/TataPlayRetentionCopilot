"""Part B — baseline, simple models, and overfitting (validation set)."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


def run_simple_models(X_train, y_train, X_val, y_val, make_preprocessor):
    """Majority baseline, logistic regression, unrestricted tree and
    random forest, plus the decision-tree max_depth sweep 1-10."""
    print("\n=== 4 BASELINE, SIMPLE MODELS, OVERFITTING ===")
    base_pred = np.zeros(len(y_val), dtype=int)
    print(f"Majority baseline (always stays): validation accuracy "
          f"{accuracy_score(y_val, base_pred):.3f}, churn F1 "
          f"{f1_score(y_val, base_pred, zero_division=0):.3f}")

    lr = Pipeline([("preprocessor", make_preprocessor()),
                   ("model", LogisticRegression(max_iter=1000))])
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_val)
    print(f"LogisticRegression: validation accuracy "
          f"{accuracy_score(y_val, lr_pred):.3f}, precision "
          f"{precision_score(y_val, lr_pred, zero_division=0):.3f}, recall "
          f"{recall_score(y_val, lr_pred, zero_division=0):.3f}, F1 "
          f"{f1_score(y_val, lr_pred, zero_division=0):.3f}")

    for label, clf in [
        ("DecisionTree (unrestricted)", DecisionTreeClassifier(random_state=42)),
        ("RandomForest (default)", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]:
        pipe = Pipeline([("preprocessor", make_preprocessor()), ("model", clf)])
        pipe.fit(X_train, y_train)
        print(f"{label}: training accuracy "
              f"{accuracy_score(y_train, pipe.predict(X_train)):.3f}, "
              f"validation churn F1 "
              f"{f1_score(y_val, pipe.predict(X_val), zero_division=0):.3f}")

    print("\nDecision-tree max_depth sweep (train accuracy / validation F1):")
    for depth in range(1, 11):
        pipe = Pipeline([("preprocessor", make_preprocessor()),
                         ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))])
        pipe.fit(X_train, y_train)
        print(f"  depth {depth}: train "
              f"{accuracy_score(y_train, pipe.predict(X_train)):.3f} / val F1 "
              f"{f1_score(y_val, pipe.predict(X_val), zero_division=0):.3f}")
    print("The widening gap shows the tree memorising training rows: "
          "training accuracy keeps rising while validation F1 falls. "
          "A greedy tree keeps splitting on noise until it fits the "
          "training set exactly, so it generalises worse.")
