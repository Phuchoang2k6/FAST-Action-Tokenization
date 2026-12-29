import numpy as np
from src.data_generator import make_smooth_action_chunks
from src.fast.encoder import FASTEncoder
from src.fast.decoder import FASTDecoder

def test_fit_encode_decode():
    data = make_smooth_action_chunks(n=30, horizon=20, action_dim=3)
    enc = FASTEncoder(scale=10, vocab_size=1024, normalize=True).fit(list(data[:25]))
    dec = FASTDecoder(enc)
    tokens = enc.encode(data[25])
    restored = dec.decode(tokens)
    assert restored.shape == data[25].shape
    assert np.isfinite(restored).all()
