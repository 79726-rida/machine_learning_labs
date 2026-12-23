# Lab 10: Deployment and MLOps

## 1-2. Model artifact, schema, FastAPI service

Final model artifact: the Lab 7/8 `BaselineCNN` (`Lab_7/results/baseline.pt`,
986k params), same model served as ONNX in Lab 8 and benchmarked in Lab 9.
Lab 8 baseline accuracy: **0.9177** (`Lab_8/results/variant_comparison.csv`).

Input schema: a flat list of 784 float32 values (28x28 grayscale,
**already normalized** with the training stats, mean=0.2860/std=0.3530 —
the caller is responsible for preprocessing the same way training data
was). Output schema: 10 softmax class probabilities, plus the predicted
class index/label and its confidence for convenience.

`src/preprocessing.py` validates shape (must be exactly 784 values) and
range (normalized pixels are theoretically in about [-0.81, 2.02]; a wider
[-6, 6] bound is used so legitimate values are never rejected while raw
0-255 pixels or garbage input still fail clearly).

`src/main.py`: FastAPI app, model loaded once at startup
(`@app.on_event("startup")`, cached in a module-level singleton so repeated
requests don't reload it). `GET /health` reports load status. `POST
/predict` validates input and returns 400 with a clear message on bad
shape or out-of-range values, otherwise runs the model and returns
probabilities/class/confidence.

Run locally with `cd Lab_10/src && uvicorn main:app --reload`.

## 3. Tests (pytest)

`tests/conftest.py` puts `src/` on `sys.path` so tests import the app
modules directly (`cd Lab_10 && pytest tests/`).

- `test_preprocessing.py`: unit tests on `validate_and_reshape` directly —
  correct shape, wrong length, non-list input, non-numeric value,
  out-of-range value, and that the declared boundary values (-6/6) are
  still accepted.
- `test_api.py`: `TestClient` tests against the real app — `/health`,
  a real Fashion-MNIST test image through `/predict` (checked against its
  true label), wrong-length input (400), out-of-range input (400), and a
  missing field (422, FastAPI's own schema validation).
- `test_regression.py`: runs the first 1000 Fashion-MNIST test images
  through `/predict` and checks accuracy against a threshold = Lab 8
  baseline accuracy (0.9177) minus 0.02 = **0.8977**.

All 12 tests pass in ~3.5s (`python -m pytest tests/ -v`).

## 4. Load test (Locust) vs. Lab 9 offline numbers

`locustfile.py` hammers `/predict` with a fixed, valid Fashion-MNIST test
image. Server: `uvicorn main:app` on 127.0.0.1:8123, single worker process.
Run per concurrency level: `locust -f locustfile.py --headless -u <c> -r
<c> --run-time 15s --host http://127.0.0.1:8123`
(`results/locust_raw/c{1,10,50,100}_stats.csv`, consolidated by
`src/summarize_load_test.py` into `results/load_test.csv`).

| concurrency | requests/s | p50 | p95 | p99 | failures |
|---|---|---|---|---|---|
| 1 | 27.6 | 2 ms | 2 ms | 3 ms | 0 |
| 10 | 294.5 | 3 ms | 6 ms | 11 ms | 0 |
| 50 | 447.6 | 80 ms | 120 ms | 180 ms | 0 |
| 100 | 427.1 | 190 ms | 320 ms | 600 ms | 0 |

Lab 9 offline single-sample numbers (same model, no HTTP, no server):
p50=0.221ms, p95=0.561ms, p99=0.619ms.

At concurrency 1, online p50 is already **~9x** the offline p50 (2ms vs.
0.22ms) — that gap is HTTP/ASGI overhead (request parsing, Pydantic
validation, JSON serialization) that the Lab 9 numbers never had to pay,
since those timed the model call directly in-process. From there, latency
climbs steeply and non-linearly with concurrency: p50 roughly triples from
1→10, then jumps ~27x from 10→50, by which point online p50 is **360x**
the offline figure. Throughput (req/s) actually *drops slightly* from
concurrency 50 to 100 (447.6 → 427.1) while latency keeps climbing — the
classic saturation pattern of a single-process server queueing more
requests than it can serve concurrently: this one `uvicorn` worker handles
model inference synchronously, so requests past the small sweet spot queue
up and wait rather than run in parallel, no failures only because nothing
times out.

## 5. GitHub Actions CI

`.github/workflows/lab10-ci.yml` runs on every push touching `Lab_10/**`:
checkout, set up Python 3.12, `pip install -r requirements.txt`, then
`cd Lab_10 && pytest tests/ -v`.

- Passing run: commit "Add Lab 10 GitHub Actions CI workflow" —
  [run 51315660828](https://github.com/79726-rida/machine_learning_labs/actions/runs/51315660828),
  green, 2m19s.
- Deliberately failing run: commit "Lower regression threshold to demo a
  failing CI run" set `test_regression.py`'s threshold to an impossible
  0.99 (true accuracy is ~0.9x) —
  [run 51316196986](https://github.com/79726-rida/machine_learning_labs/actions/runs/51316196986),
  red, fails at the `Run tests` step with the regression test's assertion
  message. The threshold was reverted to `LAB8_BASELINE_ACC - 0.02` in the
  next commit, which re-passes.

## 6. Monitoring

### Request logging

`src/request_log.py` appends one JSON line per prediction to
`logs/requests.jsonl` (gitignored -- it's a live, growing log, not a
checked-in artifact): time, a short sha256 hash of the input pixels, the
per-image mean normalized intensity (the feature drift is checked on),
prediction, confidence, and inference latency. `src/main.py` was
refactored so `/predict` and any other caller share one
`predict_and_log()` function, so there's exactly one code path that logs --
no risk of the endpoint and a batch/offline caller logging differently.
Only successful predictions are logged (a rejected, invalid request never
reached the model, so there's no prediction/confidence/latency to log for
it).

### Drift detection

`src/build_reference.py` computes the per-image mean normalized intensity
for 1000 real training images once, as the fixed reference distribution
(`results/drift_reference.csv`). `src/drift.py` compares that reference
against a recent window of logged requests with `scipy.stats.ks_2samp`
and Population Stability Index (10 bins on the reference's own quantiles),
alerting if p < 0.01 or PSI > 0.2.

`src/simulate_drift.py` demonstrates both outcomes against the real log
file: 200 ordinary test images (no alert), then 200 images with every
pixel shifted by +1.5 (simulating something like an upstream brightness/
exposure change), re-checked against the same reference
(`results/drift_check_demo.json`, backed by the real
`results/requests_log_demo.jsonl` snapshot of `logs/requests.jsonl`):

| batch | KS statistic | p-value | PSI | alert |
|---|---|---|---|---|
| normal | 0.061 | 0.551 | 0.069 | no |
| shifted (+1.5) | 0.994 | ~1e-223 | 12.43 | **yes** |

The shifted batch isn't subtle -- a uniform +1.5 shift on already-normalized
data is a large, obvious distribution change -- but that's the point of
the demo: both the KS test and PSI agree clearly (not just barely over a
threshold), while the unshifted batch sits comfortably under both.

### Retraining trigger policy

`src/retraining_policy.py` implements the stated policy exactly: retrain
if the drift alert has fired on the last 3 consecutive days, **or**
accuracy has dropped more than 5 percentage points below the Lab 8
baseline (0.9177). The worked example (`results/retraining_policy_demo.csv`)
has the alert go on at day 3 and off again at day 7: retraining triggers
once alert has held for days 3-5 (3 in a row), stays triggered through day
6, then stops triggering at day 7 once the streak breaks -- this policy is
evaluated day-by-day, not "sticky" once fired, which is worth noting
explicitly since a real deployment would probably want the trigger to stay
latched until someone acts on it, rather than silently clearing itself the
moment drift happens to look normal for one day.

### Hidden technical debt

Two concrete sources in this exact system, not generic ones:

1. **Pipeline jungle across lab folders.** Training (Lab 6/7), pruning/
   quantization/export (Lab 8), offline benchmarking (Lab 9), and serving
   (Lab 10) are five separate folders with their own scripts, connected
   only by relative paths reaching across folders
   (`Lab_10/src/model.py` loads `../../Lab_7/results/baseline.pt`,
   Lab 9 loaded the same path plus Lab 8's ONNX export). Nothing enforces
   that they stay in sync -- if Lab 7's training script changes the
   normalization stats, every downstream script that hardcodes
   `mean=0.2860, std=0.3530` (there are now four copies of that constant,
   in Lab 9 and Lab 10 alone) goes silently stale rather than failing.
2. **Hardcoded baseline instead of a read dependency.** The regression
   test's threshold and the retraining policy's baseline accuracy are both
   the literal constant `0.9177`, typed by hand from reading
   `Lab_8/results/variant_comparison.csv` once, not loaded from that file.
   If Lab 8 is ever rerun and its baseline accuracy changes, both of these
   safety checks keep using the old number until someone remembers to
   update them by hand -- the dependency is real but undeclared anywhere
   in code.

## 7. Commit

Individual project milestone: this FastAPI service is the deployed
prototype (Docker not used -- kept out of scope since the task marks it
optional). Everything above is committed and pushed in the usual lab
history.
