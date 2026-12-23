"""Task 6: retraining trigger policy.

Retrain when either holds:
  - the drift alert has fired for 3 consecutive days, or
  - measured accuracy has dropped more than 5 percentage points below
    the Lab 8 baseline (0.9177).
"""
import csv
import os

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
BASELINE_ACC = 0.9177
ACCURACY_DROP_TRIGGER = 0.05
CONSECUTIVE_DAYS_TRIGGER = 3


def drift_triggered(daily_alerts):
    if len(daily_alerts) < CONSECUTIVE_DAYS_TRIGGER:
        return False
    return all(daily_alerts[-CONSECUTIVE_DAYS_TRIGGER:])


def accuracy_triggered(current_acc, baseline_acc=BASELINE_ACC):
    return (baseline_acc - current_acc) > ACCURACY_DROP_TRIGGER


def should_retrain(daily_alerts, current_acc):
    return drift_triggered(daily_alerts) or accuracy_triggered(current_acc)


if __name__ == "__main__":
    # worked example: 7 days of monitoring, drift alert flips on day 4 and
    # stays on, accuracy only dips a little (not enough on its own)
    demo_days = [
        {"day": 1, "alert": False, "accuracy": 0.918},
        {"day": 2, "alert": False, "accuracy": 0.915},
        {"day": 3, "alert": True, "accuracy": 0.912},
        {"day": 4, "alert": True, "accuracy": 0.905},
        {"day": 5, "alert": True, "accuracy": 0.900},
        {"day": 6, "alert": True, "accuracy": 0.895},
        {"day": 7, "alert": False, "accuracy": 0.890},
    ]

    rows = []
    alerts_so_far = []
    for d in demo_days:
        alerts_so_far.append(d["alert"])
        retrain = should_retrain(alerts_so_far, d["accuracy"])
        rows.append({**d, "retrain_triggered": retrain})
        print(d["day"], d["alert"], d["accuracy"], "-> retrain:", retrain)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(f"{RESULTS_DIR}/retraining_policy_demo.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["day", "alert", "accuracy", "retrain_triggered"])
        writer.writeheader()
        writer.writerows(rows)
