
import numpy as np
from scipy.fft import dct, idct


def apply_dct(actions: np.ndarray) -> np.ndarray:
    """
    Transform action chunks from time domain to frequency domain.

    Args:
        actions: Array with shape (H, D).

    Returns:
        DCT coefficients with shape (H, D).
    """

    actions = np.asarray(actions, dtype=np.float64)

    if actions.ndim != 2:
        raise ValueError("Actions must be a 2D array with shape (H, D).")

    if actions.shape[0] == 0 or actions.shape[1] == 0:
        raise ValueError("Actions must not have an empty dimension.")

    coefficients = dct(
        actions,
        type=2,
        axis=0,
        norm="ortho"
    )

    return coefficients


def apply_inverse_dct(coefficients: np.ndarray) -> np.ndarray:
    """
    Transform DCT coefficients back to the time domain.
    """

    coefficients = np.asarray(coefficients, dtype=np.float64)

    if coefficients.ndim != 2:
        raise ValueError("Coefficients must be a 2D array.")

    if coefficients.shape[0] == 0 or coefficients.shape[1] == 0:
        raise ValueError("Coefficients must not have an empty dimension.")

    actions = idct(
        coefficients,
        type=2,
        axis=0,
        norm="ortho"
    )

    return actions
