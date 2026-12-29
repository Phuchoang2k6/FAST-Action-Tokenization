
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Project root: thư mục chứa data/, src/, scripts/, results/
ROOT_DIR = Path(__file__).resolve().parents[1]

SCALE_CSV = ROOT_DIR / "results" / "scale_ablation.csv"
COMPARISON_CSV = ROOT_DIR / "results" / "comparison_metrics.csv"
OUTPUT_DIR = ROOT_DIR / "results" / "figures"


def load_data():
    """Load CSV files and validate required columns."""

    if not SCALE_CSV.exists():
        raise FileNotFoundError(f"Cannot find: {SCALE_CSV}")

    if not COMPARISON_CSV.exists():
        raise FileNotFoundError(f"Cannot find: {COMPARISON_CSV}")

    scale_df = pd.read_csv(SCALE_CSV)
    comparison_df = pd.read_csv(COMPARISON_CSV)

    required_scale = {
        "scale",
        "token_count",
        "compression_ratio",
        "mse",
        "mae",
    }

    required_comparison = {
        "model",
        "token_count",
        "compression_ratio",
        "mse",
        "mae",
        "encode_seconds",
        "decode_seconds",
    }

    missing_scale = required_scale - set(scale_df.columns)
    missing_comparison = required_comparison - set(comparison_df.columns)

    if missing_scale:
        raise ValueError(
            f"Missing columns in scale_ablation.csv: {missing_scale}"
        )

    if missing_comparison:
        raise ValueError(
            f"Missing columns in comparison_metrics.csv: {missing_comparison}"
        )

    return scale_df, comparison_df


def save_line_plot(df, x, y, xlabel, ylabel, title, filename):
    """Create and save an annotated line chart."""

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        df[x],
        df[y],
        marker="o",
        linewidth=2.5,
        markersize=8,
        color="#4C78A8"
    )

    # Display actual experimental scales
    ax.set_xticks(df[x])

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    # Add space for annotations
    ax.set_ylim(0, df[y].max() * 1.15)
    ax.margins(x=0.08)

    # Annotate each experimental point
    for x_val, y_val in zip(df[x], df[y]):

        if y == "compression_ratio":
            label = f"{y_val:.2f}×"
        else:
            label = f"{y_val:.6f}"

        ax.annotate(
            label,
            (x_val, y_val),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold"
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def save_bar_plot(df, x, y, xlabel, ylabel, title, filename):
    """Create and save a bar chart."""

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = {
        "Naive": "#4C78A8",
        "FAST": "#F58518"
    }

    bar_colors = [
        colors.get(str(model), "#4C78A8")
        for model in df[x]
    ]

    bars = ax.bar(
        df[x],
        df[y],
        width=0.55,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.6
    )

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # Add space above bars
    ax.set_ylim(0, max(df[y]) * 1.15)

    # Display values according to metric
    for bar in bars:
        height = bar.get_height()

        if y == "token_count":
            label = f"{height:.2f}".rstrip("0").rstrip(".")

        elif y in ["mse", "mae"]:
            label = f"{height:.6f}"

        elif y in ["encode_ms", "decode_ms"]:
            label = f"{height:.4f}"

        else:
            label = f"{height:.2f}"

        ax.annotate(
            label,
            (bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold"
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():
    scale_df, comparison_df = load_data()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ======================================
    # 1. Aggregate Scale Ablation
    # ======================================

    scale_summary = (
        scale_df.groupby("scale")
        .agg(
            token_count=("token_count", "mean"),
            compression_ratio=("compression_ratio", "mean"),
            mse=("mse", "mean"),
            mae=("mae", "mean"),
        )
        .reset_index()
        .sort_values("scale")
    )

    # ======================================
    # 2. Scale Ablation: Compression Ratio
    # ======================================

    save_line_plot(
        scale_summary,
        x="scale",
        y="compression_ratio",
        xlabel="Quantization Scale",
        ylabel="Compression Ratio",
        title="Compression Ratio vs Quantization Scale",
        filename="compression_vs_scale.png",
    )

    # ======================================
    # 3. Scale Ablation: MSE
    # ======================================

    save_line_plot(
        scale_summary,
        x="scale",
        y="mse",
        xlabel="Quantization Scale",
        ylabel="Mean Squared Error",
        title="Reconstruction MSE vs Quantization Scale",
        filename="mse_vs_scale.png",
    )

    # ======================================
    # 4. Scale Ablation: MAE
    # ======================================

    save_line_plot(
        scale_summary,
        x="scale",
        y="mae",
        xlabel="Quantization Scale",
        ylabel="Mean Absolute Error",
        title="Reconstruction MAE vs Quantization Scale",
        filename="mae_vs_scale.png",
    )

    # ======================================
    # 5. Aggregate Naive vs FAST
    # ======================================

    comparison_summary = (
        comparison_df.groupby("model")
        .agg(
            token_count=("token_count", "mean"),
            compression_ratio=("compression_ratio", "mean"),
            mse=("mse", "mean"),
            mae=("mae", "mean"),

            # Each CSV value is the median latency
            # measured for one test chunk.
            encode_seconds=("encode_seconds", "mean"),
            decode_seconds=("decode_seconds", "mean"),
        )
        .reset_index()
    )

    # Keep a consistent order in charts
    model_order = ["Naive", "FAST"]

    comparison_summary["model"] = pd.Categorical(
        comparison_summary["model"],
        categories=model_order,
        ordered=True,
    )

    comparison_summary = (
        comparison_summary.sort_values("model").reset_index(drop=True)
    )

    # ======================================
    # 6. Naive vs FAST: Token Count
    # ======================================

    save_bar_plot(
        comparison_summary,
        x="model",
        y="token_count",
        xlabel="Method",
        ylabel="Mean Token Count",
        title="Naive vs FAST: Token Count",
        filename="naive_vs_fast_tokens.png",
    )

    # ======================================
    # 7. Naive vs FAST: MSE
    # ======================================

    save_bar_plot(
        comparison_summary,
        x="model",
        y="mse",
        xlabel="Method",
        ylabel="Mean MSE",
        title="Naive vs FAST: Reconstruction MSE",
        filename="naive_vs_fast_mse.png",
    )

    # ======================================
    # 8. Naive vs FAST: MAE
    # ======================================

    save_bar_plot(
        comparison_summary,
        x="model",
        y="mae",
        xlabel="Method",
        ylabel="Mean MAE",
        title="Naive vs FAST: Reconstruction MAE",
        filename="naive_vs_fast_mae.png",
    )

    # ======================================
    # 9. Encode Time Comparison
    # ======================================

    comparison_summary["encode_ms"] = (
        comparison_summary["encode_seconds"] * 1000
    )

    save_bar_plot(
        comparison_summary,
        x="model",
        y="encode_ms",
        xlabel="Method",
        ylabel="Latency (ms)",
        title="Naive vs FAST: Encoding Latency",
        filename="naive_vs_fast_encode_time.png",
    )

    # ======================================
    # 10. Decode Time Comparison
    # ======================================

    comparison_summary["decode_ms"] = (
        comparison_summary["decode_seconds"] * 1000
    )

    save_bar_plot(
        comparison_summary,
        x="model",
        y="decode_ms",
        xlabel="Method",
        ylabel="Latency (ms)",
        title="Naive vs FAST: Decoding Latency",
        filename="naive_vs_fast_decode_time.png",
    )

    # ======================================
    # 11. Print Results
    # ======================================

    print("\n===== SCALE ABLATION SUMMARY =====")
    print(scale_summary.round(6).to_string(index=False))

    print("\n===== NAIVE VS FAST SUMMARY =====")

    display_summary = comparison_summary[
        [
            "model",
            "token_count",
            "compression_ratio",
            "mse",
            "mae",
            "encode_ms",
            "decode_ms",
        ]
    ]

    print(display_summary.round(6).to_string(index=False))

    # ======================================
    # 12. Calculate Main Comparisons
    # ======================================

    naive = comparison_summary[
        comparison_summary["model"] == "Naive"
    ].iloc[0]

    fast = comparison_summary[
        comparison_summary["model"] == "FAST"
    ].iloc[0]

    token_reduction = (
        (naive["token_count"] - fast["token_count"])
        / naive["token_count"]
        * 100
    )

    encode_slowdown = fast["encode_seconds"] / naive["encode_seconds"]
    decode_slowdown = fast["decode_seconds"] / naive["decode_seconds"]

    print("\n===== KEY COMPARISON =====")
    print(f"FAST token reduction: {token_reduction:.2f}%")
    print(f"FAST encode slowdown: {encode_slowdown:.2f}x")
    print(f"FAST decode slowdown: {decode_slowdown:.2f}x")

    print(f"\nFigures saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
