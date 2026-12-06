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

## 4. Cleaning and transformation (task 4)

`src/clean.py`:
- `train_test_split(..., test_size=0.30, random_state=42, stratify=class)` —
  **split happens before any cleaning statistic is computed.**
- Exact duplicate rows are dropped **from train only** (`drop_duplicates`),
  after the split: 34,189 → 34,165 rows (**24 dropped**). Test stays at
  14,653 rows, untouched.
- `AdultPreprocessor` (a small `BaseEstimator`/`TransformerMixin`) is then
  **fit on the deduplicated train split only**: per-numeric-column median
  and 1st/99th-percentile clip bounds, per-categorical-column mode. The same
  fitted object is applied to transform both train and test — test never
  contributes to any imputation value or clip bound.
- The fitted preprocessor is saved with `joblib.dump` to
  `results/preprocessor.joblib`.

## 5. Feature engineering (task 5)

`src/features.py` adds, from already-cleaned numeric columns (pure
arithmetic, so computing them the same way on train and test adds no
leakage):
- `capital_net = capital-gain - capital-loss`
- `hours_per_age = hours-per-week / (age - 16)` (`age` is already validated
  ≥ 17, so the denominator is always ≥ 1)

A LogisticRegression baseline (`StandardScaler` + `OneHotEncoder` in a
`ColumnTransformer`, `max_iter=1000`) is trained and evaluated twice on the
same leakage-free train/test split (`results/feature_eval.csv`):

| variant | accuracy | F1 (`>50K`) |
|---|---|---|
| without derived features | 0.8540 | 0.6601 |
| with derived features | **0.8578** | **0.6696** |

Both metrics improve with the two derived features added, suggesting they
carry real signal beyond what the raw numeric columns already encode (most
likely `capital_net` cleanly separating the small group with large
capital-gain, which the raw gain/loss columns do too but less directly
after clipping).

## 6. Label-quality check (task 6)

`src/label_quality.py`, run on the full raw dataset (duplicate-conflict
pairs can span the eventual split, so this check runs before/outside the
leakage-sensitive cleaning path):

- **Duplicate-conflict audit**: grouping all 48,842 rows by every feature
  column finds **5 groups (10 rows total)** where two otherwise-identical
  people are labeled differently (one `<=50K`, one `>50K`) —
  `results/label_quality_report.md`. This is a real, if small, source of
  label noise inherent to the dataset (two real people can share every
  recorded feature and still have different true incomes).
- **50-row manual-review sample**: `results/label_quality_sample.csv`
  (seed 42). An automated rule-based pre-screen (simultaneous
  capital-gain/loss, a very young age paired with a non-single
  marital-status, near-zero hours with a reported workclass) flagged
  **1/50** rows as worth a closer look. This pre-screen is a proxy, not a
  substitute for a human actually reading all 50 rows against the data
  dictionary — that pass is still worth doing before the lab session.

## 7. Hashing, config, and data card (task 7)

`src/hash_and_card.py` concatenates the cleaned, feature-engineered train
and test splits (`data/processed_adult.csv`, gitignored like other raw/
derived data files — see root `.gitignore`), computes its SHA256, and
writes:
- `results/config.yaml`: schema, split, cleaning, and derived-feature
  parameters, plus the processed dataset's shape and hash.
- [`data_card.md`](../data_card.md): source, license, size, known biases
  (demographic skew, 1994-census staleness, the 10 duplicate-conflict
  rows), and privacy concerns.

**Reproducibility.** `src/run_pipeline.py` chains every step above behind
one command:

```
cd Lab_4/src && python run_pipeline.py
```

Verified by running it twice: both runs produce the identical processed
dataset shape `(48818, 16)` and the identical hash
`35d49ce520b6a9575c848137e4e4cd1ab67897f7fecc74a016baf54f4f7249f2`.

## 8. Conclusions

1. The pipeline is leakage-free by construction, not just by claim: every
   statistic that could leak test information (impute values, clip bounds,
   which rows count as duplicates) is computed strictly after the split and
   strictly from train, and the same fitted transform is then applied
   unchanged to test.
2. The dataset itself is clean at the schema/range level (0 validation
   violations across all 48,842 rows) — the real data-quality issues here
   are the kind range checks can't catch: 10 rows with conflicting labels
   on identical features, and historical demographic bias baked into the
   1994 census population.
3. The two derived features are worth keeping — they improve both accuracy
   and F1 over the raw cleaned features on an identical split, so they add
   information rather than just redundant computation.
4. One command (`run_pipeline.py`) regenerates the full validation report,
   leakage-free split, trained preprocessor, feature evaluation,
   label-quality audit, and a byte-identical processed dataset/hash on
   every run, satisfying the lab's reproducibility requirement directly.
