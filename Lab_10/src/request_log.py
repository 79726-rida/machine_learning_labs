import hashlib
import json
import os
import time

LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "logs", "requests.jsonl")


def log_request(pixels, predicted_class, confidence, latency_ms):
    input_hash = hashlib.sha256(json.dumps(pixels).encode()).hexdigest()[:16]
    mean_intensity = sum(pixels) / len(pixels)
    record = {
        "time": time.time(),
        "input_hash": input_hash,
        "mean_intensity": mean_intensity,
        "prediction": predicted_class,
        "confidence": confidence,
        "latency_ms": latency_ms,
    }
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")
    return record


def read_log():
    if not os.path.exists(LOG_PATH):
        return []
    with open(LOG_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]
