import numpy as np
from src.fast.flattening import flatten_frequency_major, unflatten_frequency_major

def test_flatten_round_trip():
    x = np.arange(20).reshape(4, 5)
    assert np.array_equal(unflatten_frequency_major(flatten_frequency_major(x), 4, 5), x)
