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


def benchmark_call(
    function,
    *args,
    warmup=5,
    repeats=30,
    **kwargs
):
    """
    Benchmark a function with warm-up and repeated measurements.

    Returns:
        result: Output of the last measured execution.
        stats: Timing statistics in seconds.
    """
    if warmup < 0:
        raise ValueError("warmup must be non-negative.")

    if repeats <= 0:
        raise ValueError("repeats must be positive.")

    # 1. Warm-up: execute without recording time
    for _ in range(warmup):
        function(*args, **kwargs)

    # 2. Repeated measurements
    times = []
    result = None

    for _ in range(repeats):
        start = time.perf_counter()

        result = function(*args, **kwargs)

        elapsed = time.perf_counter() - start
        times.append(elapsed)

    # 3. Calculate statistics
    return result, {
        "mean_seconds": float(np.mean(times)),
        "median_seconds": float(np.median(times)),
        "min_seconds": float(np.min(times)),
        "max_seconds": float(np.max(times)),
        "repeats": repeats,
        "warmup": warmup,
    }
