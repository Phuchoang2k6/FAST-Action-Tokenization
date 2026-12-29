import numpy as np
from scipy.fft import dct, idct

def apply_dct(actions):
    x = np.asarray(actions, dtype=np.float64)
    if x.ndim not in (2, 3):
        raise ValueError("Expected [H,D] or [B,H,D].")
    return dct(x, type=2, axis=-2, norm="ortho")

def apply_inverse_dct(coefficients):
    x = np.asarray(coefficients, dtype=np.float64)
    if x.ndim not in (2, 3):
        raise ValueError("Expected [H,D] or [B,H,D].")
    return idct(x, type=2, axis=-2, norm="ortho")
