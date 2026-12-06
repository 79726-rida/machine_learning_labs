"""Task 3: schema, range, and null-policy validation.

Only reports violations; never mutates or drops rows from `df`. Cleaning
(task 4) is the only step allowed to change the data, and only on the
train split.
"""
import csv
import os

import pandas as pd

from schema import CATEGORICAL_COLS, NULLABLE_COLS, NUMERIC_COLS, RANGES, TARGET_COL, TYPES

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def check_types(df):
    violations = []
    for col, expected in TYPES.items():
        if expected == "int":
            ok = pd.api.types.is_integer_dtype(df[col]) or pd.api.types.is_float_dtype(df[col])
        else:
            ok = isinstance(df[col].dtype, pd.CategoricalDtype) or df[col].dtype == object
        if not ok:
            violations.append({"check": "type", "column": col,
                                "detail": f"expected {expected}, got {df[col].dtype}"})
    return violations


def check_ranges(df):
    violations = []
    for col, (lo, hi) in RANGES.items():
        bad = df[(df[col] < lo) | (df[col] > hi)]
        if len(bad) > 0:
            violations.append({"check": "range", "column": col,
                                "detail": f"{len(bad)} rows outside [{lo}, {hi}] "
                                          f"(min={df[col].min()}, max={df[col].max()})"})
    return violations


def check_nulls(df):
    violations = []
    null_counts = {}
    for col in CATEGORICAL_COLS:
        n_null = int(df[col].isna().sum())
        null_counts[col] = n_null
        if n_null > 0 and col not in NULLABLE_COLS:
            violations.append({"check": "null", "column": col,
                                "detail": f"{n_null} missing values in a column not marked nullable"})
    for col in NUMERIC_COLS:
        n_null = int(df[col].isna().sum())
        null_counts[col] = n_null
        if n_null > 0:
            violations.append({"check": "null", "column": col,
                                "detail": f"{n_null} missing values in a numeric column (unexpected)"})
    return violations, null_counts


def check_schema_shape(df):
    violations = []
    missing_cols = set(TYPES) - set(df.columns)
    extra_cols = set(df.columns) - set(TYPES)
    if missing_cols:
        violations.append({"check": "shape", "column": ",".join(sorted(missing_cols)),
                            "detail": "column(s) expected by the schema are missing"})
    if extra_cols:
        violations.append({"check": "shape", "column": ",".join(sorted(extra_cols)),
                            "detail": "column(s) present but not in the schema"})
    return violations


def run_validation(df):
    violations = []
    violations += check_schema_shape(df)
    violations += check_types(df)
    violations += check_ranges(df)
    null_violations, null_counts = check_nulls(df)
    violations += null_violations

    report = {
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "n_violations": len(violations),
        "violations": violations,
        "null_counts": null_counts,
    }
    return report


def write_report(report, path_prefix=None):
    path_prefix = path_prefix or RESULTS_DIR
    os.makedirs(path_prefix, exist_ok=True)

    with open(os.path.join(path_prefix, "validation_violations.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["check", "column", "detail"])
        writer.writeheader()
        writer.writerows(report["violations"])

    lines = [
        "# Validation report\n",
        f"- rows: {report['n_rows']}\n",
        f"- columns: {report['n_cols']}\n",
        f"- total violations: {report['n_violations']}\n",
        "\n## Null counts per column\n",
    ]
    for col, n in report["null_counts"].items():
        nullable = " (allowed)" if col in NULLABLE_COLS else ""
        lines.append(f"- {col}: {n}{nullable}\n")

    lines.append("\n## Violations\n")
    if not report["violations"]:
        lines.append("None.\n")
    else:
        for v in report["violations"]:
            lines.append(f"- [{v['check']}] {v['column']}: {v['detail']}\n")

    with open(os.path.join(path_prefix, "validation_report.md"), "w") as f:
        f.writelines(lines)


if __name__ == "__main__":
    from ingest import ingest

    df = ingest()
    report = run_validation(df)
    write_report(report)
    print(f"{report['n_violations']} violation(s) logged "
          f"(see results/validation_report.md)")
