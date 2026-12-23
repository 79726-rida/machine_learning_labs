import numpy as np
from scipy.stats import ks_2samp

P_VALUE_ALERT_THRESHOLD = 0.01
PSI_ALERT_THRESHOLD = 0.2


def population_stability_index(reference, recent, bins=10):
    reference = np.asarray(reference)
    recent = np.asarray(recent)
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    rec_counts, _ = np.histogram(recent, bins=edges)

    ref_pct = np.clip(ref_counts / len(reference), 1e-6, None)
    rec_pct = np.clip(rec_counts / len(recent), 1e-6, None)

    return float(np.sum((rec_pct - ref_pct) * np.log(rec_pct / ref_pct)))


def check_drift(reference, recent):
    stat, p_value = ks_2samp(reference, recent)
    psi = population_stability_index(reference, recent)
    alert = bool((p_value < P_VALUE_ALERT_THRESHOLD) or (psi > PSI_ALERT_THRESHOLD))
    return {
        "ks_statistic": float(stat),
        "p_value": float(p_value),
        "psi": psi,
        "alert": alert,
    }
