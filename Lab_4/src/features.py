"""Task 5: derived features, evaluated without touching the test set's fit.

capital_net = capital-gain - capital-loss
hours_per_age = hours-per-week / (age - 16)

Both are computed from already-cleaned (imputed, clipped) columns using
plain arithmetic -- no statistic is fit on them, so computing them
identically on train and test introduces no leakage.
"""
import csv
import os

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from schema import CATEGORICAL_COLS, NUMERIC_COLS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def add_derived_features(X):
    X = X.copy()
    X["capital_net"] = X["capital-gain"] - X["capital-loss"]
    X["hours_per_age"] = X["hours-per-week"] / (X["age"] - 16)
    return X


def make_pipeline(numeric_cols, categorical_cols):
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def evaluate(X_train, y_train, X_test, y_test, numeric_cols, categorical_cols, label):
    pipe = make_pipeline(numeric_cols, categorical_cols)
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, pos_label=">50K")
    print(f"{label}: accuracy={acc:.4f} f1={f1:.4f}")
    return {"variant": label, "accuracy": acc, "f1": f1}


def run(X_train, y_train, X_test, y_test):
    rows = []
    rows.append(evaluate(X_train, y_train, X_test, y_test, NUMERIC_COLS, CATEGORICAL_COLS,
                          "without_derived_features"))

    X_train_fe = add_derived_features(X_train)
    X_test_fe = add_derived_features(X_test)
    fe_numeric_cols = NUMERIC_COLS + ["capital_net", "hours_per_age"]
    rows.append(evaluate(X_train_fe, y_train, X_test_fe, y_test, fe_numeric_cols, CATEGORICAL_COLS,
                          "with_derived_features"))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "feature_eval.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", "accuracy", "f1"])
        writer.writeheader()
        writer.writerows(rows)

    return rows


if __name__ == "__main__":
    from ingest import ingest
    from clean import split_and_clean

    df = ingest()
    cleaned = split_and_clean(df)
    run(cleaned["X_train"], cleaned["y_train"], cleaned["X_test"], cleaned["y_test"])
