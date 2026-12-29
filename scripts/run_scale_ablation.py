
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import csv
import numpy as np

from src.data_generator import make_smooth_action_chunks
from src.fast.encoder import FASTEncoder
from src.fast.decoder import FASTDecoder
from src.evaluation.metrics import (
    reconstruction_metrics,
    compression_metrics
)


def main():
    # 1. Generate data
    data = make_smooth_action_chunks(
        n=200,
        horizon=50,
        action_dim=7,
        seed=42
    )

    train = data[:160]
    test = data[160:]

    # 2. Scales to evaluate
    scales = [5, 10, 20, 50]

    results = []

    # 3. Evaluate each scale
    for scale in scales:
        print(f"\n===== SCALE {scale} =====")

        encoder = FASTEncoder(
            scale=scale,
            vocab_size=1024,
            normalize=True
        )

        # Fit only on training data
        encoder.fit(list(train))

        decoder = FASTDecoder(encoder)

        scale_rows = []

        for i, chunk in enumerate(test):
            tokens = encoder.encode(chunk)

            restored = decoder.decode(tokens)

            metrics = reconstruction_metrics(
                chunk,
                restored
            )

            comp = compression_metrics(
                chunk.size,
                len(tokens)
            )

            row = {
                "scale": scale,
                "sample": i,
                **metrics,
                **comp
            }

            scale_rows.append(row)
            results.append(row)

        # 4. Print summary for this scale
        print(
            f"Mean token count: "
            f"{np.mean([r['token_count'] for r in scale_rows]):.2f}"
        )

        print(
            f"Mean compression ratio: "
            f"{np.mean([r['compression_ratio'] for r in scale_rows]):.2f}"
        )

        print(
            f"Mean MSE: "
            f"{np.mean([r['mse'] for r in scale_rows]):.6f}"
        )

        print(
            f"Mean MAE: "
            f"{np.mean([r['mae'] for r in scale_rows]):.6f}"
        )

    # 5. Save detailed results
    output = Path("results/scale_ablation.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved results: {output}")


if __name__ == "__main__":
    main()
