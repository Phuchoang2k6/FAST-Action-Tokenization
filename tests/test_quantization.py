import numpy as np
from src.fast.quantization import quantize, dequantize

def test_quantization_shape_and_type():
    x = np.array([[0.1, -0.2], [0.3, 0.4]])
    q = quantize(x, scale=10)
    assert q.dtype == np.int32
    assert q.shape == x.shape
    assert np.allclose(dequantize(q, 10), np.round(x * 10) / 10)
