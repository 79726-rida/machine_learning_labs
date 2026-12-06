"""Task 3: the Adult dataset schema, shared by validation and cleaning.

The raw frame from `fetch_openml(name='adult', version=2, as_frame=True)` names
the target column `class`, not `income` as in the lab manual's schema text;
the two refer to the same column (`<=50K` / `>50K`). We validate it under its
real name (`class`) and call it "income" in prose/reports.

This openml version also already decodes the original UCI '?' marker to NaN
for category columns (there is no literal '?' category left), so the null
check below tests for NaN rather than the literal string '?'. Both represent
the same "missing" semantics the manual's null policy describes.
"""

TARGET_COL = "class"

TYPES = {
    "age": "int",
    "workclass": "category",
    "fnlwgt": "int",
    "education": "category",
    "education-num": "int",
    "marital-status": "category",
    "occupation": "category",
    "relationship": "category",
    "race": "category",
    "sex": "category",
    "capital-gain": "int",
    "capital-loss": "int",
    "hours-per-week": "int",
    "native-country": "category",
    TARGET_COL: "category",  # "income" in the manual
}

RANGES = {
    "age": (17, 90),
    "hours-per-week": (1, 99),
    "capital-gain": (0, 99999),
    "capital-loss": (0, 4356),
}

NUMERIC_COLS = [c for c, t in TYPES.items() if t == "int"]
CATEGORICAL_COLS = [c for c, t in TYPES.items() if t == "category" and c != TARGET_COL]

# Columns that can legitimately be missing ('?' in the original UCI data,
# decoded to NaN by this openml version).
NULLABLE_COLS = ["workclass", "occupation", "native-country"]
