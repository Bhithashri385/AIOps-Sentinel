"""Descriptive distribution drift check using empirical KS distance."""
import numpy as np

def compare(reference, current, threshold=.20):
    r = np.sort(np.asarray(reference,dtype=float))
    c = np.sort(np.asarray(current,dtype=float))
    if len(r)<30 or len(c)<30 or not np.isfinite(r).all() or not np.isfinite(c).all():
        raise ValueError("At least 30 finite measurements required per window")
    grid = np.unique(np.concatenate([r,c]))
    distance = float(np.max(np.abs(np.searchsorted(r,grid,side="right")/len(r)-np.searchsorted(c,grid,side="right")/len(c))))
    return {"ks_distance":distance,"threshold":threshold,"drift_flag":distance>=threshold,
            "reference_count":len(r),"current_count":len(c),"reference_mean":float(r.mean()),
            "current_mean":float(c.mean()),
            "note":"Heuristic feature-distribution shift, not statistically calibrated or proof of degraded model accuracy."}
