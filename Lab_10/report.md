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
