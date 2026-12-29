
import numpy as np
import pytest

from src.fast.bpe import IntegerBPE


def make_fitted_bpe():
    """Create a fitted BPE tokenizer for testing."""
    training_sequences = [
        np.array([-32768, -100, -1, 0, 1, 100, 32767] * 3),
        np.array([0, 1, 2, 3, -1, -2] * 3),
    ]

    return IntegerBPE(
        vocab_size=300,
        min_frequency=2
    ).fit(training_sequences)


def test_bpe_round_trip():
    """Encoding and decoding must preserve integer values exactly."""
    bpe = make_fitted_bpe()

    original = np.array([
        -32768, -12345, -100, -1, 0, 1, 100, 12345, 32767
    ])

    token_ids = bpe.encode(original)
    decoded = bpe.decode(token_ids)

    np.testing.assert_array_equal(decoded, original)


def test_bpe_handles_signed_integers():
    """BPE must correctly handle negative, zero and positive values."""
    bpe = make_fitted_bpe()

    original = np.array([-500, -10, -1, 0, 1, 10, 500])

    decoded = bpe.decode(bpe.encode(original))

    np.testing.assert_array_equal(decoded, original)


def test_bpe_handles_integer_boundaries():
    """BPE must support the full signed 16-bit integer range."""
    bpe = make_fitted_bpe()

    original = np.array([-32768, 32767])

    decoded = bpe.decode(bpe.encode(original))

    np.testing.assert_array_equal(decoded, original)


def test_bpe_rejects_out_of_range_values():
    """Values outside signed 16-bit range must raise ValueError."""
    bpe = make_fitted_bpe()

    with pytest.raises(ValueError):
        bpe.encode(np.array([-32769, 0]))

    with pytest.raises(ValueError):
        bpe.encode(np.array([0, 32768]))


def test_bpe_requires_fit_before_encode_or_decode():
    """Encoding and decoding before fit must raise RuntimeError."""
    bpe = IntegerBPE()

    with pytest.raises(RuntimeError):
        bpe.encode(np.array([1, 2, 3]))

    with pytest.raises(RuntimeError):
        bpe.decode([0])


def test_bpe_rejects_empty_training_data():
    """BPE must reject empty training sequences."""
    bpe = IntegerBPE()

    with pytest.raises(ValueError):
        bpe.fit([])

    with pytest.raises(ValueError):
        bpe.fit([[], []])


def test_bpe_rejects_out_of_range_training_data():
    """BPE must reject invalid values during training."""
    bpe = IntegerBPE()

    with pytest.raises(ValueError):
        bpe.fit([np.array([-32769, 0, 1])])

    with pytest.raises(ValueError):
        bpe.fit([np.array([0, 1, 32768])])
