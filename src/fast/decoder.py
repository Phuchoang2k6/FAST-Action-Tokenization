import numpy as np
from .dct import apply_inverse_dct
from .quantization import dequantize
from .flattening import unflatten_frequency_major

class FASTDecoder:
    def __init__(self, encoder):
        if not encoder.fitted:
            raise RuntimeError("Encoder must be fitted before creating decoder.")
        self.encoder = encoder


    def decode(self, token_ids):
        enc = self.encoder
        q = enc.bpe.decode(token_ids)

        matrix = unflatten_frequency_major(
            q, enc.horizon, enc.action_dim
        )

        coefficients = dequantize(matrix, enc.scale)
        normalized_or_original = apply_inverse_dct(coefficients)

        if enc.normalize:
            return enc.normalizer.inverse_transform(normalized_or_original)

        return normalized_or_original


    def decode_batch(self, batch_ids):
        return [self.decode(ids) for ids in batch_ids]
