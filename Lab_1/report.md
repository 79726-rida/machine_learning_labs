# Lab 1: Environment and First System Measurements

## 1. Goal

Set up a reproducible Python environment, train two baseline classifiers on
the Breast Cancer Wisconsin dataset, measure their system cost (training
time, inference latency, model size, memory), and judge where each model
could realistically be deployed against fixed Cloud/Edge/Mobile/TinyML
resource budgets.

## 2. Method

- Environment: Python 3.12.15 venv with the manual's pinned package versions
  (`requirements.txt`). Deviations: Python 3.11.8 was unavailable on this
  machine, so 3.12 was used instead; `pyarrow==16.1.0` was dropped to
  `15.0.2` because `mlflow==2.14.1` requires `pyarrow<16`. Full resolved
  versions are in `results/versions.txt`.
- Data: `load_breast_cancer(return_X_y=True)`, 70/30 stratified split,
  `random_state=42`.
- Models: `LogisticRegression(max_iter=1000, random_state=42)` and
  `RandomForestClassifier(n_estimators=100, random_state=42)`.
- Timing: training time is the median of 5 runs after 1 warm-up run;
  single-sample inference time is the median of 100 repeated predictions.
- Model size: `joblib.dump` to `results/model_<name>.joblib`, size read from
  disk.
- Memory: RSS delta (`psutil.Process().memory_info().rss`) measured around
  training and around 100 repeated inferences.
- Deployment fit: each model's inference memory delta, inference latency,
  and model size are checked against the manual's exact Cloud/Edge/Mobile/
  TinyML budgets.

## 3. Results

**Baseline accuracy** (`results/baseline_accuracy.csv`)

| model | test accuracy |
|---|---|
| LogisticRegression | 0.9415 |
| RandomForestClassifier | 0.9357 |

**System measurements** (`results/system_measurements.csv`)

| model | train time (median, s) | infer time (median, s) | size (KB) | train mem Δ (MB) | infer mem Δ (MB) |
|---|---|---|---|---|---|
| LogisticRegression | 0.0862 | 0.000081 | 1.08 | 0.016 | 0.000 |
| RandomForestClassifier | 0.0715 | 0.001076 | 284.09 | 0.453 | 0.031 |

**Deployment fit** (`results/deployment_fit.csv`)

| model | Cloud | Edge | Mobile | TinyML |
|---|---|---|---|---|
| LogisticRegression | fits | fits | fits | fits |
| RandomForestClassifier | fits | fits | fits | fails (size 284.09 KB > 100 KB budget) |

## 4. Conclusions

1. For this dataset, the much cheaper LogisticRegression model is actually
   slightly more accurate than the 100-tree RandomForest (0.9415 vs 0.9357),
   so the extra ensemble complexity buys nothing here — size and inference
   cost should decide between them, not accuracy.
2. Both models are so small and fast that latency is never the limiting
   factor at any deployment tier; the only real constraint that separates
   them is model size, where RandomForest's 284 KB exceeds the 100 KB TinyML
   budget while LogisticRegression's 1 KB fits everywhere.
3. LogisticRegression is the only one of the two models that is TinyML-
   viable; if the target is a microcontroller-class device, that pushes the
   choice towards the linear model even though both would be acceptable
   on Cloud, Edge, or Mobile hardware.
