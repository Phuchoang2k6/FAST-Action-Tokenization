import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import csv
import numpy as np
from src.data_generator import make_smooth_action_chunks
from src.fast.encoder import FASTEncoder
from src.fast.decoder import FASTDecoder
from src.evaluation.metrics import reconstruction_metrics, compression_metrics, timed_call

def main():
    data = make_smooth_action_chunks(n=200, horizon=50, action_dim=7)
    train, test = data[:160], data[160:]
    encoder = FASTEncoder(scale=10, vocab_size=1024, normalize=True)
    encoder.fit(list(train))
    decoder = FASTDecoder(encoder)

    rows = []
    for i, chunk in enumerate(test):
        tokens, enc_time = timed_call(encoder.encode, chunk)
        restored, dec_time = timed_call(decoder.decode, tokens)
        metrics = reconstruction_metrics(chunk, restored)
        comp = compression_metrics(chunk.size, len(tokens))
        rows.append({
            "sample": i,
            **metrics,
            **comp,
            "encode_seconds": enc_time,
            "decode_seconds": dec_time,
        })

    output = Path("results/metrics.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Evaluated {len(rows)} test chunks")
    print(f"Mean token count: {np.mean([r['token_count'] for r in rows]):.2f}")
    print(f"Mean compression ratio: {np.mean([r['compression_ratio'] for r in rows]):.2f}")
    print(f"Mean MSE: {np.mean([r['mse'] for r in rows]):.6f}")
    print(f"Saved: {output}")

if __name__ == "__main__":
    main()
