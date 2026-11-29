"""Part B — preprocessing without leakage.

One ColumnTransformer, fitted on the training rows only; every later
model is a Pipeline that contains it.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .feature_engineering import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def make_preprocessor(numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_FEATURES):
    """One ColumnTransformer, exactly as the brief specifies.

    Numeric: median imputer, then StandardScaler.
    Categorical: most-frequent imputer, then one-hot (unknown ignored).
    sparse_output=False only so tree models receive a dense array;
    the encoded values are unchanged.
    """
    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ])
