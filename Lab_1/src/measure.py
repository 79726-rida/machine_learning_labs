import csv
import time

import joblib
import numpy as np
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.data import load_data

N_TRAIN_RUNS = 5
N_INFER_RUNS = 100


def median_training_time(model_fn, X_train, y_train):
    times = []
    for i in range(1 + N_TRAIN_RUNS):
        model = model_fn()
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        t1 = time.perf_counter()
        if i > 0:  # discard warm-up run
            times.append(t1 - t0)
    return np.median(times), model


def median_inference_time(model, X_test):
    sample = X_test[:1]
    model.predict(sample)  # warm-up
    times = []
    for _ in range(N_INFER_RUNS):
        t0 = time.perf_counter()
        model.predict(sample)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return np.median(times)


def peak_memory_mb(fn):
    process = psutil.Process()
    before = process.memory_info().rss
    result = fn()
    after = process.memory_info().rss
    return result, (after - before) / (1024 ** 2)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()

    model_fns = {
        "LogisticRegression": lambda: LogisticRegression(max_iter=1000, random_state=42),
        "RandomForestClassifier": lambda: RandomForestClassifier(n_estimators=100, random_state=42),
    }

    rows = []
    for name, model_fn in model_fns.items():
        train_time, model = median_training_time(model_fn, X_train, y_train)
        _, train_mem_mb = peak_memory_mb(lambda: model_fn().fit(X_train, y_train))

        infer_time = median_inference_time(model, X_test)
        _, infer_mem_mb = peak_memory_mb(lambda: [model.predict(X_test[:1]) for _ in range(N_INFER_RUNS)])

        model_path = f"results/model_{name}.joblib"
        joblib.dump(model, model_path)
        import os
        size_bytes = os.path.getsize(model_path)

        rows.append({
            "model": name,
            "train_time_median_s": round(train_time, 6),
            "infer_time_median_s": round(infer_time, 6),
            "model_size_bytes": size_bytes,
            "model_size_kb": round(size_bytes / 1024, 2),
            "train_mem_delta_mb": round(train_mem_mb, 3),
            "infer_mem_delta_mb": round(infer_mem_mb, 3),
        })
        print(rows[-1])

    with open("results/system_measurements.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
