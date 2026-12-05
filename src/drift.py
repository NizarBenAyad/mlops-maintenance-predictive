import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import NUMERIC

PSI_THRESHOLD = 0.2
DRIFT_WINDOW = 200
MIN_DRIFT_SAMPLES = 100


def psi(reference, current, bins=10):
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref = np.clip(ref, 1e-4, None)
    cur = np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def compute_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    result = {}
    for f in NUMERIC:
        value = psi(reference[f].to_numpy(dtype=float), current[f].to_numpy(dtype=float))
        result[f] = {
            "psi": round(value, 4),
            "ks_pvalue": round(float(ks_2samp(reference[f], current[f]).pvalue), 6),
            "derive": value > PSI_THRESHOLD,
        }
    return result
