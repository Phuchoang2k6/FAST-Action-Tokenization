import numpy as np

def flatten_frequency_major(matrix):
    """Flatten [H,D] so each frequency row contributes all dimensions."""
    x = np.asarray(matrix)
    if x.ndim != 2:
        raise ValueError("Expected a [horizon, action_dim] matrix.")
    return x.reshape(-1)

def unflatten_frequency_major(sequence, horizon, action_dim):
    x = np.asarray(sequence)
    if x.size != horizon * action_dim:
        raise ValueError("Sequence length does not match requested shape.")
    return x.reshape(horizon, action_dim)
