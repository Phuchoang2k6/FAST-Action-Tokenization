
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
    compression_metrics,
    benchmark_call
)

from src.baseline.naive_discretization import (
    discretize,
    reconstruct
)


def main():
    # ==========================================
    # 1. Generate data and split
    # ==========================================
    data = make_smooth_action_chunks(
        n=200,
        horizon=50,
        action_dim=7,
        seed=42
    )

    train, test = data[:160], data[160:]

    print("===== DATASET =====")
    print(f"Total chunks: {len(data)}")
    print(f"Training chunks: {len(train)}")
    print(f"Testing chunks: {len(test)}")
    print(f"Chunk shape: {data[0].shape}")

    all_rows = []

    # Benchmark configuration
    WARMUP = 5
    REPEATS = 30

    # ==========================================
    # 2. Evaluate Naive baseline
    # ==========================================
    print("\n===== EVALUATING NAIVE =====")

    naive_low = -1.0
    naive_high = 1.0
    naive_bins = 256

    for i, chunk in enumerate(test):

        # Encode benchmark
        tokens, enc_stats = benchmark_call(
            discretize,
            chunk,
            bins=naive_bins,
            low=naive_low,
            high=naive_high,
            warmup=WARMUP,
            repeats=REPEATS
        )

        # Decode benchmark
        restored, dec_stats = benchmark_call(
            reconstruct,
            tokens,
            bins=naive_bins,
            low=naive_low,
            high=naive_high,
            warmup=WARMUP,
            repeats=REPEATS
        )

        # Reconstruction metrics
        metrics = reconstruction_metrics(
            chunk,
            restored
        )

        # Compression metrics
        comp = compression_metrics(
            chunk.size,
            tokens.size
        )

        all_rows.append({
            "model": "Naive",
            "sample": i,

            **metrics,
            **comp,

            "encode_seconds": enc_stats["median_seconds"],
            "decode_seconds": dec_stats["median_seconds"],

            "encode_mean_seconds": enc_stats["mean_seconds"],
            "decode_mean_seconds": dec_stats["mean_seconds"],

            "encode_min_seconds": enc_stats["min_seconds"],
            "decode_min_seconds": dec_stats["min_seconds"],

            "encode_max_seconds": enc_stats["max_seconds"],
            "decode_max_seconds": dec_stats["max_seconds"],

            "warmup": WARMUP,
            "repeats": REPEATS
        })

    # ==========================================
    # 3. Evaluate FAST
    # ==========================================
    print("\n===== EVALUATING FAST =====")

    encoder = FASTEncoder(
        scale=10,
        vocab_size=1024,
        normalize=True
    )

    # Fit only on training data
    encoder.fit(list(train))

    decoder = FASTDecoder(encoder)

    for i, chunk in enumerate(test):

        # Encode benchmark
        tokens, enc_stats = benchmark_call(
            encoder.encode,
            chunk,
            warmup=WARMUP,
            repeats=REPEATS
        )

        # Decode benchmark
        restored, dec_stats = benchmark_call(
            decoder.decode,
            tokens,
            warmup=WARMUP,
            repeats=REPEATS
        )

        # Reconstruction metrics
        metrics = reconstruction_metrics(
            chunk,
            restored
        )

        # Compression metrics
        comp = compression_metrics(
            chunk.size,
            len(tokens)
        )

        all_rows.append({
            "model": "FAST",
            "sample": i,

            **metrics,
            **comp,

            "encode_seconds": enc_stats["median_seconds"],
            "decode_seconds": dec_stats["median_seconds"],

            "encode_mean_seconds": enc_stats["mean_seconds"],
            "decode_mean_seconds": dec_stats["mean_seconds"],

            "encode_min_seconds": enc_stats["min_seconds"],
            "decode_min_seconds": dec_stats["min_seconds"],

            "encode_max_seconds": enc_stats["max_seconds"],
            "decode_max_seconds": dec_stats["max_seconds"],

            "warmup": WARMUP,
            "repeats": REPEATS
        })

    # ==========================================
    # 4. Save per-sample comparison
    # ==========================================
    output = Path("results/comparison_metrics.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(all_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(all_rows)

    # ==========================================
    # 5. Print summary
    # ==========================================
    for model in ["Naive", "FAST"]:

        model_rows = [
            row for row in all_rows
            if row["model"] == model
        ]

        print(f"\n===== {model} =====")

        print(
            f"Mean token count: "
            f"{np.mean([r['token_count'] for r in model_rows]):.2f}"
        )

        print(
            f"Mean compression ratio: "
            f"{np.mean([r['compression_ratio'] for r in model_rows]):.2f}"
        )

        print(
            f"Mean MSE: "
            f"{np.mean([r['mse'] for r in model_rows]):.6f}"
        )

        print(
            f"Mean MAE: "
            f"{np.mean([r['mae'] for r in model_rows]):.6f}"
        )

        print(
            f"Mean encode time: "
            f"{np.mean([r['encode_seconds'] for r in model_rows]) * 1000:.4f} ms"
        )

        print(
            f"Mean decode time: "
            f"{np.mean([r['decode_seconds'] for r in model_rows]) * 1000:.4f} ms"
        )

        print(
            f"Mean encode time (mean): "
            f"{np.mean([r['encode_mean_seconds'] for r in model_rows]) * 1000:.4f} ms"
        )

        print(
            f"Mean decode time (mean): "
            f"{np.mean([r['decode_mean_seconds'] for r in model_rows]) * 1000:.4f} ms"
        )

    # ==========================================
    # 6. Print FAST vs Naive speed comparison
    # ==========================================
    naive_rows = [
        row for row in all_rows
        if row["model"] == "Naive"
    ]

    fast_rows = [
        row for row in all_rows
        if row["model"] == "FAST"
    ]

    naive_encode = np.mean([
        row["encode_seconds"] for row in naive_rows
    ])

    fast_encode = np.mean([
        row["encode_seconds"] for row in fast_rows
    ])

    naive_decode = np.mean([
        row["decode_seconds"] for row in naive_rows
    ])

    fast_decode = np.mean([
        row["decode_seconds"] for row in fast_rows
    ])

    print("\n===== SPEED COMPARISON =====")

    print(
        f"FAST encode / Naive encode: "
        f"{fast_encode / naive_encode:.2f}x"
    )

    print(
        f"FAST decode / Naive decode: "
        f"{fast_decode / naive_decode:.2f}x"
    )

    print(f"\nSaved comparison: {output}")


if __name__ == "__main__":
    main()
