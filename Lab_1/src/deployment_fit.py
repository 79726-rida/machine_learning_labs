import csv

BUDGETS = {
    "Cloud": {"mem_min_mb": 1024, "mem_max_mb": None, "latency_ms": 100, "size_kb": 500 * 1024},
    "Edge": {"mem_min_mb": 256, "mem_max_mb": 1024, "latency_ms": 50, "size_kb": 50 * 1024},
    "Mobile": {"mem_min_mb": 64, "mem_max_mb": 256, "latency_ms": 20, "size_kb": 10 * 1024},
    "TinyML": {"mem_min_mb": None, "mem_max_mb": 256 / 1024, "latency_ms": 10, "size_kb": 100},
}


def fits(measured_mem_mb, measured_latency_ms, measured_size_kb, budget):
    mem_ok = budget["mem_max_mb"] is None or measured_mem_mb <= budget["mem_max_mb"]
    latency_ok = measured_latency_ms <= budget["latency_ms"]
    size_ok = measured_size_kb <= budget["size_kb"]
    return mem_ok, latency_ok, size_ok


if __name__ == "__main__":
    with open("results/system_measurements.csv") as f:
        reader = csv.DictReader(f)
        measurements = list(reader)

    rows = []
    for m in measurements:
        mem_mb = float(m["infer_mem_delta_mb"])
        latency_ms = float(m["infer_time_median_s"]) * 1000
        size_kb = float(m["model_size_kb"])

        for tier, budget in BUDGETS.items():
            mem_ok, latency_ok, size_ok = fits(mem_mb, latency_ms, size_kb, budget)
            rows.append({
                "model": m["model"],
                "tier": tier,
                "mem_ok": mem_ok,
                "latency_ok": latency_ok,
                "size_ok": size_ok,
                "fits": mem_ok and latency_ok and size_ok,
            })
            print(rows[-1])

    with open("results/deployment_fit.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
