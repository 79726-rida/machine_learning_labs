"""Task 4: leakage-free cleaning and transformation.

Order: split -> drop exact duplicates from train only -> fit imputer +
outlier-clip bounds on train only -> apply to both splits. Test is never
used to fit any statistic and is never row-dropped.
"""
import os

import joblib
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split

from schema import CATEGORICAL_COLS, NUMERIC_COLS, TARGET_COL

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
TEST_SIZE = 0.30
SEED = 42


class AdultPreprocessor(BaseEstimator, TransformerMixin):
    """Median-impute + mode-impute + 1st/99th-percentile clip, fit on train only."""

    def __init__(self, numeric_cols=NUMERIC_COLS, categorical_cols=CATEGORICAL_COLS):
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols

    def fit(self, X, y=None):
        self.medians_ = {c: X[c].median() for c in self.numeric_cols}
        self.modes_ = {c: X[c].mode(dropna=True).iloc[0] for c in self.categorical_cols}
        self.clip_bounds_ = {
            c: (X[c].quantile(0.01), X[c].quantile(0.99)) for c in self.numeric_cols
        }
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.numeric_cols:
            X[c] = X[c].fillna(self.medians_[c])
            lo, hi = self.clip_bounds_[c]
            X[c] = X[c].clip(lower=lo, upper=hi)
        for c in self.categorical_cols:
            X[c] = X[c].astype("object").fillna(self.modes_[c]).astype("category")
        return X


def split_and_clean(df):
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )

    train_df = X_train.copy()
    train_df[TARGET_COL] = y_train
    n_before = len(train_df)
    train_df = train_df.drop_duplicates(keep="first")
    n_dropped = n_before - len(train_df)
    print(f"dropped {n_dropped} exact duplicate row(s) from train only "
          f"({n_before} -> {len(train_df)})")

    X_train_dedup = train_df.drop(columns=[TARGET_COL])
    y_train_dedup = train_df[TARGET_COL]

    preprocessor = AdultPreprocessor()
    preprocessor.fit(X_train_dedup)

    X_train_clean = preprocessor.transform(X_train_dedup)
    X_test_clean = preprocessor.transform(X_test)  # test rows untouched in count

    os.makedirs(RESULTS_DIR, exist_ok=True)
    joblib.dump(preprocessor, os.path.join(RESULTS_DIR, "preprocessor.joblib"))

    return {
        "X_train": X_train_clean,
        "y_train": y_train_dedup,
        "X_test": X_test_clean,
        "y_test": y_test,
        "n_train_dropped_duplicates": n_dropped,
        "preprocessor": preprocessor,
    }


if __name__ == "__main__":
    from ingest import ingest

    df = ingest()
    result = split_and_clean(df)
    print(f"train: {result['X_train'].shape}, test: {result['X_test'].shape}")
    print("preprocessor saved to results/preprocessor.joblib")
