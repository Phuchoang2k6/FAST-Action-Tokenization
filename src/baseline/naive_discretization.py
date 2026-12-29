import numpy as np

def discretize(actions, bins=256, low=-1.0, high=1.0):
    """Per-value uniform binning baseline. Returns integer IDs."""
    if bins < 2 or high <= low:
        raise ValueError("Invalid bins or range.")
    x = np.asarray(actions, dtype=np.float64)
    clipped = np.clip(x, low, high)
    ids = np.floor((clipped - low) / (high - low) * bins).astype(int)
    return np.clip(ids, 0, bins - 1)

def reconstruct(ids, bins=256, low=-1.0, high=1.0):
    ids = np.asarray(ids, dtype=int)
    return low + (ids + 0.5) / bins * (high - low)
