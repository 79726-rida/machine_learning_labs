# Label-quality report

## Duplicate-conflict audit
- conflicting feature-row groups: 5
- total rows involved: 10

| rows in group | labels present |
|---|---|
| 2 | <=50K, >50K |
| 2 | <=50K, >50K |
| 2 | <=50K, >50K |
| 2 | <=50K, >50K |
| 2 | <=50K, >50K |

## 50-row manual-review sample
- sample saved to `results/label_quality_sample.csv` (seed=42)
- automated pre-screen flagged 1/50 row(s) for an impossible-looking value combination (see the `flags` column)
- this pre-screen is a rule-based proxy for a few checks (simultaneous capital-gain/loss, very young age with a non-single marital status, near-zero hours with a reported workclass); it does **not** replace actually reading all 50 rows against the data dictionary by hand, which is still needed to sign this check off.
