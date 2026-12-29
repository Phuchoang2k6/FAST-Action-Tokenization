
import numpy as np

from src.fast.dct import apply_dct, apply_inverse_dct


def test_dct_reconstruction():
    # 50 time steps, 7 action dimensions
    actions = np.random.rand(50, 7)

    coefficients = apply_dct(actions)
    reconstructed = apply_inverse_dct(coefficients)

    assert coefficients.shape == actions.shape
    assert reconstructed.shape == actions.shape

    # DCT + inverse DCT should reconstruct original data
    assert np.allclose(
        actions,
        reconstructed,
        atol=1e-10
    )


if __name__ == "__main__":
    test_dct_reconstruction()
    print("DCT test passed!")
