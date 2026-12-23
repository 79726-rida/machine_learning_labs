import csv
import os

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
LAB9_PERCENTILES = os.path.join(os.path.dirname(__file__), "..", "..", "Lab_9", "results", "latency_percentiles.csv")

CONCURRENCIES = [1, 10, 50, 100]

if __name__ == "__main__":
    with open(LAB9_PERCENTILES) as f:
        reader = csv.DictReader(f)
        lab9 = next(reader)
    offline_p50 = float(lab9["p50_ms"])
    offline_p95 = float(lab9["p95_ms"])
    offline_p99 = float(lab9["p99_ms"])

    rows = []
    for c in CONCURRENCIES:
        with open(f"{RESULTS_DIR}/locust_raw/c{c}_stats.csv") as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r["Name"] == "/predict":
                    rows.append({
                        "concurrency": c,
                        "requests": int(r["Request Count"]),
                        "failures": int(r["Failure Count"]),
                        "requests_per_s": float(r["Requests/s"]),
                        "p50_ms": float(r["50%"]),
                        "p95_ms": float(r["95%"]),
                        "p99_ms": float(r["99%"]),
                        "p50_vs_offline_x": float(r["50%"]) / offline_p50,
                        "p95_vs_offline_x": float(r["95%"]) / offline_p95,
                        "p99_vs_offline_x": float(r["99%"]) / offline_p99,
                    })
                    break

    with open(f"{RESULTS_DIR}/load_test.csv", "w", newline="") as f:
        fieldnames = ["concurrency", "requests", "failures", "requests_per_s",
                      "p50_ms", "p95_ms", "p99_ms",
                      "p50_vs_offline_x", "p95_vs_offline_x", "p99_vs_offline_x"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Lab 9 offline (batch=1, single process, no HTTP): p50={offline_p50}ms p95={offline_p95}ms p99={offline_p99}ms")
    for r in rows:
        print(r)
