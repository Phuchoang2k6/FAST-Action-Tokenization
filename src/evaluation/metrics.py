import time
import numpy as np

def reconstruction_metrics(original, reconstructed):
    x = np.asarray(original, dtype=float)
    y = np.asarray(reconstructed, dtype=float)
    if x.shape != y.shape:
        raise ValueError("Original and reconstructed arrays must have same shape.")
    error = x - y
    return {
        "mse": float(np.mean(error ** 2)),
        "mae": float(np.mean(np.abs(error))),
        "max_abs_error": float(np.max(np.abs(error))),
    }

def compression_metrics(original_value_count, token_count):
    if original_value_count <= 0 or token_count <= 0:
        raise ValueError("Counts must be positive.")
    return {
        "original_value_count": int(original_value_count),
        "token_count": int(token_count),
        "compression_ratio": float(original_value_count / token_count),
    }

def timed_call(function, *args, **kwargs):
    start = time.perf_counter()
    result = function(*args, **kwargs)
    return result, time.perf_counter() - start
