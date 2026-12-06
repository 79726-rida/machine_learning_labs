# Data Card: UCI Adult (Census Income)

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
  34165 train rows (24 exact duplicates dropped, train only),
  14653 test rows (untouched).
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
  5 group(s) of rows with identical features but
  different income labels (10 rows total) -- a small but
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
- Processed dataset SHA256: `35d49ce520b6a9575c848137e4e4cd1ab67897f7fecc74a016baf54f4f7249f2`
- Full pipeline configuration: `results/config.yaml`.
