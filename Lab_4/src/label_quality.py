"""Task 6: label-quality check -- duplicate-conflict audit + 50-row manual sample.

Runs on the full ingested (raw) dataset, since duplicate-conflict pairs can
span the eventual train/test split; this is a read-only quality audit, not
part of the leakage-sensitive cleaning pipeline.
"""
import os

import pandas as pd

from schema import TARGET_COL

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
SAMPLE_SEED = 42
SAMPLE_SIZE = 50


def duplicate_conflict_audit(df):
    feature_cols = [c for c in df.columns if c != TARGET_COL]
    # Treat NaNs consistently (as a literal marker) so groupby can see
    # duplicate rows that include them -- pandas groupby otherwise drops
    # any row with a NaN key by default.
    key_df = df.copy()
    key_df[feature_cols] = key_df[feature_cols].astype(object).where(
        key_df[feature_cols].notna(), "__NA__"
    )

    group_sizes = key_df.groupby(feature_cols, observed=True).size()
    dup_keys = group_sizes[group_sizes > 1].index

    conflicts = []
    if len(dup_keys) > 0:
        grouped = key_df.groupby(feature_cols, observed=True)
        for k in dup_keys:
            idx = grouped.groups[k]
            labels = df.loc[idx, TARGET_COL].unique()
            if len(labels) > 1:
                conflicts.append({"n_rows": len(idx), "labels": sorted(map(str, labels))})

    n_conflicting_groups = len(conflicts)
    n_conflicting_rows = sum(c["n_rows"] for c in conflicts)
    return n_conflicting_groups, n_conflicting_rows, conflicts


def impossible_value_flags(row):
    """Objective, rule-based pre-screen for a human reviewer -- not a
    substitute for actually reading the 50 rows against the data dictionary.
    """
    flags = []
    if row["capital-gain"] > 0 and row["capital-loss"] > 0:
        flags.append("capital-gain and capital-loss both > 0 in the same row")
    if row["age"] <= 19 and row["marital-status"] not in ("Never-married",):
        flags.append(f"age {row['age']} with marital-status '{row['marital-status']}'")
    if row["hours-per-week"] <= 5 and row["workclass"] not in ("?", None) and not pd.isna(row["workclass"]):
        flags.append(f"hours-per-week={row['hours-per-week']} with a reported workclass")
    return "; ".join(flags)


def sample_for_manual_review(df):
    sample = df.sample(n=SAMPLE_SIZE, random_state=SAMPLE_SEED).copy()
    sample["flags"] = sample.apply(impossible_value_flags, axis=1)
    return sample


def run(df):
    n_groups, n_rows, conflicts = duplicate_conflict_audit(df)
    sample = sample_for_manual_review(df)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    sample.to_csv(os.path.join(RESULTS_DIR, "label_quality_sample.csv"), index=False)

    n_flagged = (sample["flags"] != "").sum()

    with open(os.path.join(RESULTS_DIR, "label_quality_report.md"), "w") as f:
        f.write("# Label-quality report\n\n")
        f.write("## Duplicate-conflict audit\n")
        f.write(f"- conflicting feature-row groups: {n_groups}\n")
        f.write(f"- total rows involved: {n_rows}\n")
        if conflicts:
            f.write("\n| rows in group | labels present |\n|---|---|\n")
            for c in conflicts[:20]:
                f.write(f"| {c['n_rows']} | {', '.join(c['labels'])} |\n")
            if len(conflicts) > 20:
                f.write(f"\n... and {len(conflicts) - 20} more group(s).\n")
        f.write("\n## 50-row manual-review sample\n")
        f.write(f"- sample saved to `results/label_quality_sample.csv` (seed={SAMPLE_SEED})\n")
        f.write(f"- automated pre-screen flagged {n_flagged}/{SAMPLE_SIZE} row(s) for "
                "an impossible-looking value combination (see the `flags` column)\n")
        f.write("- this pre-screen is a rule-based proxy for a few checks (simultaneous "
                "capital-gain/loss, very young age with a non-single marital status, near-zero "
                "hours with a reported workclass); it does **not** replace actually reading all "
                "50 rows against the data dictionary by hand, which is still needed to sign this "
                "check off.\n")

    print(f"duplicate-conflict groups: {n_groups} ({n_rows} rows)")
    print(f"sample flagged {n_flagged}/{SAMPLE_SIZE} rows for manual follow-up")
    return n_groups, n_rows, n_flagged


if __name__ == "__main__":
    from ingest import ingest

    df = ingest()
    run(df)
