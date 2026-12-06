# Lab 4: Data Pipeline and Quality

## 1. Problem Definition

**Inputs.** 14 features describing a US Census respondent: `age`, `workclass`,
`fnlwgt`, `education`, `education-num`, `marital-status`, `occupation`,
`relationship`, `race`, `sex`, `capital-gain`, `capital-loss`,
`hours-per-week`, `native-country` — a mix of numeric (age, fnlwgt,
education-num, capital-gain, capital-loss, hours-per-week) and categorical
(the rest) fields, with missing values present in `workclass`, `occupation`,
and `native-country`.

**Output.** Binary income class: whether the respondent's income is `>50K`
or `<=50K` (column named `class` in this openml release, referred to as
"income" throughout this report and the manual).

**Success metric.** Accuracy and F1 (positive class `>50K`) of a
LogisticRegression baseline trained on the processed features — used here
to check that derived features and the cleaning pipeline don't hurt
predictive signal, not to optimize a production model.

**Constraints.**
- **No leakage**: the train/test split happens before any statistic
  (imputation values, clip percentiles, dedup) is computed, and every such
  statistic is fit on train only, then applied unchanged to test.
- **Reproducible pipeline**: a single entry point (`src/run_pipeline.py`)
  re-runs ingestion → validation → cleaning → feature engineering →
  label-quality audit → hashing/config/data-card from a fixed seed, so
  re-running it reproduces the same processed-dataset hash.

## 2. Ingestion (task 2)

`src/ingest.py` calls `fetch_openml(name='adult', version=2, as_frame=True)`
and returns the frame completely unmodified (no renaming, no dropping,
no imputation) — cleaning only happens in the task 4 step, and only on the
train split. Logged shape: **48,842 rows, 15 columns**, matching the lab
manual exactly.

## 3. Validation (task 3)

Schema defined in `src/schema.py`: per-column expected dtype (int vs.
category), numeric ranges for `age` (17-90), `hours-per-week` (1-99),
`capital-gain` (0-99999), and `capital-loss` (0-4356), and a null policy
that allows missing values only in `workclass`, `occupation`, and
`native-country`.

One documented deviation: this openml release already decodes the UCI
dataset's literal `'?'` marker to `NaN` for categorical columns (there is no
`'?'` category left to check against), so the null check tests for `NaN`
rather than the string `'?'` — same missing-data semantics, different
encoding. The target column is also named `class` here rather than
`income`; it's validated under its real name and called "income" in prose.

`src/validate.py` runs the checks and writes `results/validation_report.md`
and `results/validation_violations.csv` **without modifying or dropping any
row** (all it can do here is report).

**Result**: 0 schema/range violations across all 48,842 rows.
Null counts: `workclass` 2,799, `occupation` 2,809, `native-country` 857 —
all in columns the schema marks nullable; no other column has missing
values.

<!-- Sections 4-7 (cleaning/transformation, feature engineering,
label-quality audit, hashing/config/data card, one-command reproducibility)
are added in the next commit. -->
