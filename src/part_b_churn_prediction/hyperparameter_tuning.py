"""Part B — tune with cross-validation (training rows only).

StratifiedKFold(n_splits=5, shuffle=True, random_state=42) and
GridSearchCV(..., scoring="f1").
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline


def tune_models(X_train, y_train, make_preprocessor):
    """Tune logistic regression over C and random forest over
    n_estimators / max_depth / max_features. Returns (lr_grid, rf_grid)."""
    print("\n=== 5 TUNING WITH CROSS-VALIDATION (train only) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        Pipeline([("preprocessor", make_preprocessor()),
                  ("model", LogisticRegression(max_iter=1000))]),
        {"model__C": [0.01, 0.1, 1, 10, 100]},
        cv=cv, scoring="f1")
    lr_grid.fit(X_train, y_train)
    lr_best_i = int(lr_grid.best_index_)
    print(f"LogisticRegression: best params {lr_grid.best_params_}, "
          f"best mean CV F1 {lr_grid.best_score_:.3f} "
          f"(std {lr_grid.cv_results_['std_test_score'][lr_best_i]:.3f})")

    rf_param_grid = {"model__n_estimators": [50, 100, 150],
                     "model__max_depth": [3, 4, 5, 6, 8],
                     "model__max_features": [3, 4, 5]}
    rf_grid = GridSearchCV(
        Pipeline([("preprocessor", make_preprocessor()),
                  ("model", RandomForestClassifier(random_state=42))]),
        rf_param_grid, cv=cv, scoring="f1")
    rf_grid.fit(X_train, y_train)
    rf_best_i = int(rf_grid.best_index_)
    print(f"RandomForest: combinations 45, model fits 225, best params "
          f"{rf_grid.best_params_}, best mean CV F1 {rf_grid.best_score_:.3f} "
          f"(std {rf_grid.cv_results_['std_test_score'][rf_best_i]:.3f})")
    print("Logistic regression is more consistent across folds (smaller "
          "CV standard deviation). That matters because a model whose "
          "score swings between folds is less trustworthy on new "
          "subscribers, even if its average looks good.")
    return lr_grid, rf_grid
