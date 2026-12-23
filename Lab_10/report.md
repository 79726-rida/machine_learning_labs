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
