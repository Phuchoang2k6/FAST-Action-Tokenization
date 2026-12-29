import numpy as np

class QuantileNormalizer:
    """Per-action-dimension quantile normalization to [-1, 1]."""
    def __init__(self, low_q=1.0, high_q=99.0):
        if not 0 <= low_q < high_q <= 100:
            raise ValueError("Require 0 <= low_q < high_q <= 100")
        self.low_q, self.high_q = low_q, high_q
        self.low = self.high = None

    def fit(self, actions):
        x = np.asarray(actions, dtype=np.float64)
        if x.ndim != 3:
            raise ValueError("Expected [samples, horizon, action_dim]")
        merged = x.reshape(-1, x.shape[-1])
        self.low = np.percentile(merged, self.low_q, axis=0)
        self.high = np.percentile(merged, self.high_q, axis=0)
        self.high = np.where(self.high <= self.low, self.low + 1e-8, self.high)
        return self

    def transform(self, actions):
        self._check()
        x = np.asarray(actions, dtype=np.float64)
        y = 2.0 * (x - self.low) / (self.high - self.low) - 1.0
        return np.clip(y, -1.0, 1.0)

    def inverse_transform(self, normalized):
        self._check()
        y = np.asarray(normalized, dtype=np.float64)
        return (y + 1.0) * 0.5 * (self.high - self.low) + self.low

    def _check(self):
        if self.low is None:
            raise RuntimeError("Normalizer has not been fitted.")
