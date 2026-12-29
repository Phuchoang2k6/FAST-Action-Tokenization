import numpy as np
from .normalization import QuantileNormalizer
from .dct import apply_dct
from .quantization import quantize
from .flattening import flatten_frequency_major
from .bpe import IntegerBPE

class FASTEncoder:
    def __init__(self, scale=10.0, vocab_size=1024, normalize=True):
        self.scale = float(scale)
        self.normalize = bool(normalize)
        self.normalizer = QuantileNormalizer() if normalize else None
        self.bpe = IntegerBPE(vocab_size=vocab_size)
        self.fitted = False
        self.horizon = self.action_dim = None

    def fit(self, action_chunks):
        chunks = [np.asarray(a, dtype=np.float64) for a in action_chunks]
        if not chunks or any(a.ndim != 2 for a in chunks):
            raise ValueError("Provide a non-empty list of [H,D] chunks.")
        shapes = {a.shape for a in chunks}
        if len(shapes) != 1:
            raise ValueError("All chunks must have identical [H,D] shape.")
        self.horizon, self.action_dim = chunks[0].shape
        if self.normalize:
            self.normalizer.fit(np.stack(chunks))
            chunks = [self.normalizer.transform(a) for a in chunks]
        integer_sequences = [
            quantize(flatten_frequency_major(apply_dct(a)), self.scale)
            for a in chunks
        ]
        self.bpe.fit(integer_sequences)
        self.fitted = True
        return self

    def encode(self, action_chunk):
        self._check()
        x = np.asarray(action_chunk, dtype=np.float64)
        if x.shape != (self.horizon, self.action_dim):
            raise ValueError(f"Expected {(self.horizon, self.action_dim)}, got {x.shape}")
        if self.normalize:
            x = self.normalizer.transform(x)
        q = quantize(flatten_frequency_major(apply_dct(x)), self.scale)
        return self.bpe.encode(q)

    def encode_batch(self, chunks):
        return [self.encode(x) for x in chunks]

    def _check(self):
        if not self.fitted:
            raise RuntimeError("Call fit(action_chunks) before encode().")
