import numpy as np

def quantize(coefficients, scale=10.0):
    if scale <= 0:
        raise ValueError("scale must be positive")
    return np.rint(np.asarray(coefficients, dtype=np.float64) * scale).astype(np.int32)

def dequantize(values, scale=10.0):
    if scale <= 0:
        raise ValueError("scale must be positive")
    return np.asarray(values, dtype=np.float64) / scale
