"""Task 2: ingestion. Reads the raw UCI Adult data without modifying it."""
import os

from sklearn.datasets import fetch_openml

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RAW_PATH = os.path.join(DATA_DIR, "adult_raw.parquet")

EXPECTED_ROWS = 48842
EXPECTED_COLS = 15


def ingest(cache=True):
    """Fetch the raw Adult frame as-is (no renaming, no cleaning, no dropping)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if cache and os.path.exists(RAW_PATH):
        import pandas as pd
        df = pd.read_parquet(RAW_PATH)
    else:
        bunch = fetch_openml(name="adult", version=2, as_frame=True)
        df = bunch.frame
        if cache:
            df.to_parquet(RAW_PATH)

    n_rows, n_cols = df.shape
    print(f"ingested: {n_rows} rows, {n_cols} columns")
    if n_rows != EXPECTED_ROWS or n_cols != EXPECTED_COLS:
        print(f"WARNING: expected {EXPECTED_ROWS} rows / {EXPECTED_COLS} columns "
              f"(lab manual), got {n_rows} / {n_cols}")

    return df


if __name__ == "__main__":
    ingest()
