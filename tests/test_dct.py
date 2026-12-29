import numpy as np
from src.fast.dct import apply_dct, apply_inverse_dct

def test_dct_round_trip():
    x = np.random.default_rng(0).normal(size=(50, 7))
    assert np.allclose(x, apply_inverse_dct(apply_dct(x)), atol=1e-10)
