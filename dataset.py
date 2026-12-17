"""Generate explicitly synthetic telemetry, with independent fault episodes."""
import numpy as np
import pandas as pd

FEATURES = ["cpu_pct", "memory_pct", "disk_busy_pct", "network_mbps"]
LAGS = 6

def generate(n=2400, seed=42):
    if n < 300:
        raise ValueError("At least 300 observations required")
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    load = 30 + 12*np.sin(t/42) + 7*np.sin(t/9)
    x = np.column_stack([
        load + rng.normal(0, 3, n),
        44 + 0.4*load + 4*np.sin(t/65) + rng.normal(0, 2, n),
        15 + 0.5*load + rng.normal(0, 4, n),
        8 + 0.65*load + rng.normal(0, 3, n),
    ])
    fault = np.zeros(n, dtype=int)
    # Independent episodes in both time partitions, no label used as a feature.
    for start in range(75, n-25, 105):
        length = int(rng.integers(9, 22))
        kind = int(rng.integers(0, 3))
        fault[start:start+length] = 1
        magnitude = rng.uniform(22, 43)
        x[start:start+length, kind] += magnitude
        x[start:start+length, 3] += rng.uniform(8, 20)
    x[:, :3] = np.clip(x[:, :3], 0, 100)
    x[:, 3] = np.maximum(x[:, 3], 0)
    frame = pd.DataFrame(x, columns=FEATURES)
    frame.insert(0, "timestamp", pd.date_range("2025-01-01", periods=n, freq="min"))
    frame["synthetic_anomaly"] = fault
    return frame
