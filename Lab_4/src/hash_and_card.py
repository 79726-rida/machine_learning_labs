"""Task 7: processed-dataset hash, config.yaml, and data_card.md."""
import hashlib
import os

import pandas as pd
import yaml

from clean import SEED, TEST_SIZE
from schema import RANGES, TARGET_COL, TYPES

LAB_ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(LAB_ROOT, "data")
RESULTS_DIR = os.path.join(LAB_ROOT, "results")
PROCESSED_PATH = os.path.join(DATA_DIR, "processed_adult.csv")


def save_processed_dataset(X_train, y_train, X_test, y_test):
    os.makedirs(DATA_DIR, exist_ok=True)

    train_df = X_train.copy()
    train_df[TARGET_COL] = y_train
    train_df["split"] = "train"

    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test
    test_df["split"] = "test"

    processed = pd.concat([train_df, test_df], ignore_index=True)
    processed.to_csv(PROCESSED_PATH, index=False)
    return processed


def sha256_of_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_config(digest, processed_shape, n_dropped_duplicates):
    config = {
        "dataset": {
            "source": "fetch_openml(name='adult', version=2, as_frame=True)",
            "raw_shape": [48842, 15],
        },
        "schema": {
            "types": TYPES,
            "ranges": {k: list(v) for k, v in RANGES.items()},
            "target_column": TARGET_COL,
        },
        "split": {
            "test_size": TEST_SIZE,
            "random_state": SEED,
            "stratify": TARGET_COL,
        },
        "cleaning": {
            "numeric_impute": "median (fit on train only)",
            "categorical_impute": "mode (fit on train only)",
            "outlier_clip_percentiles": [0.01, 0.99],
            "duplicates_dropped_from_train": n_dropped_duplicates,
        },
        "derived_features": {
            "capital_net": "capital-gain - capital-loss",
            "hours_per_age": "hours-per-week / (age - 16)",
        },
        "processed_dataset": {
            "path": "data/processed_adult.csv",
            "shape": list(processed_shape),
            "sha256": digest,
        },
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "config.yaml"), "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    return config


DATA_CARD_TEMPLATE = """# Data Card: UCI Adult (Census Income)

## Source
- Fetched via `sklearn.datasets.fetch_openml(name='adult', version=2, as_frame=True)`.
- Original source: UCI Machine Learning Repository, "Adult" / "Census Income"
  dataset, extracted from the 1994 US Census Bureau database by Ronny Kohavi
  and Barry Becker.

## License
- UCI ML Repository datasets are made available for research use; the
  OpenML mirror (`adult`, version 2) redistributes it under the same terms.
  No commercial-use restriction is declared, but it should be attributed to
  UCI/Census Bureau and not treated as a currently accurate income survey.

## Size
- Raw: 48,842 rows x 15 columns (14 features + target).
- After the leakage-free 70/30 stratified split and train-only cleaning:
  {n_train} train rows ({n_dropped} exact duplicates dropped, train only),
  {n_test} test rows (untouched).
- Missing values (original `'?'`, decoded to NaN by this openml release):
  `workclass` 2,799, `occupation` 2,809, `native-country` 857 -- all imputed
  with the train-fit mode in the cleaning step, never dropped silently.

## Known biases
- Collected from the 1994 US Census; income thresholds, occupations, and
  cost of living are decades out of date and do not reflect the present.
- Historical demographic skew: the dataset over-represents `White` under
  `race` and `Male` under `sex`, and the `>50K` label rate differs sharply
  across `sex` and `race` groups -- a model trained on it will reproduce
  those disparities unless explicitly corrected for.
- `native-country` is heavily dominated by `United-States`, so the model
  will generalize poorly to other countries by construction.
- The duplicate-conflict audit (`results/label_quality_report.md`) found
  {n_conflict_groups} group(s) of rows with identical features but
  different income labels ({n_conflict_rows} rows total) -- a small but
  real source of label noise.

## Privacy concerns
- Contains sensitive demographic attributes (`race`, `sex`,
  `marital-status`, `native-country`) alongside income-related fields.
- Although aggregated/de-identified at source, rare combinations (e.g. an
  uncommon `native-country` crossed with other fields) can make specific
  records more identifiable than they first appear; this data should not be
  joined with other personally identifying sources.
- Treat any model trained on this data as a historical/educational
  exercise, not as a basis for real income or employment decisions about
  individuals.

## Reproducibility
- One command reproduces this card and the processed-dataset hash above:
  `cd Lab_4/src && python run_pipeline.py`.
- Processed dataset SHA256: `{digest}`
- Full pipeline configuration: `results/config.yaml`.
"""


def write_data_card(digest, n_train, n_test, n_dropped, n_conflict_groups, n_conflict_rows):
    text = DATA_CARD_TEMPLATE.format(
        n_train=n_train, n_test=n_test, n_dropped=n_dropped,
        n_conflict_groups=n_conflict_groups, n_conflict_rows=n_conflict_rows,
        digest=digest,
    )
    with open(os.path.join(LAB_ROOT, "data_card.md"), "w") as f:
        f.write(text)


def run(X_train, y_train, X_test, y_test, n_dropped_duplicates, n_conflict_groups, n_conflict_rows):
    processed = save_processed_dataset(X_train, y_train, X_test, y_test)
    digest = sha256_of_file(PROCESSED_PATH)
    write_config(digest, processed.shape, n_dropped_duplicates)
    write_data_card(digest, len(X_train), len(X_test), n_dropped_duplicates,
                     n_conflict_groups, n_conflict_rows)
    print(f"processed dataset: {processed.shape}, sha256={digest}")
    return digest


if __name__ == "__main__":
    from ingest import ingest
    from clean import split_and_clean
    from label_quality import duplicate_conflict_audit

    df = ingest()
    cleaned = split_and_clean(df)
    n_groups, n_rows, _ = duplicate_conflict_audit(df)
    run(cleaned["X_train"], cleaned["y_train"], cleaned["X_test"], cleaned["y_test"],
        cleaned["n_train_dropped_duplicates"], n_groups, n_rows)
