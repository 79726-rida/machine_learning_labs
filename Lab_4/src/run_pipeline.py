"""One-command, end-to-end, leakage-free pipeline (task 7).

Usage: `cd Lab_4/src && python run_pipeline.py`
"""
import clean
import features
import hash_and_card
import label_quality
import validate
from ingest import ingest

if __name__ == "__main__":
    print("== ingest ==")
    df = ingest()

    print("\n== validate ==")
    report = validate.run_validation(df)
    validate.write_report(report)
    print(f"{report['n_violations']} violation(s) logged")

    print("\n== clean (leakage-free split + train-only fit) ==")
    cleaned = clean.split_and_clean(df)

    print("\n== feature engineering + LR baseline ==")
    features.run(cleaned["X_train"], cleaned["y_train"], cleaned["X_test"], cleaned["y_test"])

    print("\n== label quality ==")
    n_groups, n_rows, _ = label_quality.duplicate_conflict_audit(df)
    label_quality.run(df)

    print("\n== hash + config + data card ==")
    hash_and_card.run(
        cleaned["X_train"], cleaned["y_train"], cleaned["X_test"], cleaned["y_test"],
        cleaned["n_train_dropped_duplicates"], n_groups, n_rows,
    )

    print("\ndone, see ../results/ and ../data_card.md")
