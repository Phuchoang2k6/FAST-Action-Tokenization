"""Run from the project root with python -m scripts.run_ablations."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tokenizers

from src.data_generator import make_smooth_action_chunks
from src.fast.encoder import FASTEncoder
from src.fast.decoder import FASTDecoder
from src.fast.dct import apply_dct
from src.fast.flattening import flatten_frequency_major
from src.fast.quantization import quantize

OUT = ROOT / "results" / "ablations"
VOCABS = (256, 512, 1024, 2048, 4096)
HORIZONS = (5, 10, 25, 50)
SEED = 42
SCALE = 10


def evaluate(data, h, vocab):
    # Split whole trajectories before making non-overlapping windows.
    n, length, dim = data.shape
    if length % h:
        raise ValueError("Horizon must divide the source trajectory length.")
    train = data[:160].reshape(-1, h, dim)
    test = data[160:].reshape(-1, h, dim)
    enc = FASTEncoder(scale=SCALE, vocab_size=vocab, normalize=True)
    enc.fit(list(train))
    dec = FASTDecoder(enc)
    actual = enc.bpe.tokenizer.get_vocab_size()
    if not 256 <= actual <= vocab:
        raise ValueError(f"Unexpected vocabulary size: {actual}")

    records, restored = [], []
    for i, x in enumerate(test):
        ids = enc.encode(x)
        q = quantize(flatten_frequency_major(apply_dct(
            enc.normalizer.transform(x))), SCALE)
        np.testing.assert_array_equal(enc.bpe.decode(ids), np.ravel(q))
        if vocab == 256 and len(ids) != 2 * x.size:
            raise ValueError("Expected two byte symbols per coefficient.")
        y = np.asarray(dec.decode(ids))
        if y.shape != x.shape or not np.isfinite(y).all():
            raise ValueError(f"Invalid reconstruction at window {i}")
        restored.append(y)
        err = x - y
        records.append(dict(
            horizon=h, vocab_target=vocab, vocab_actual=actual,
            test_trajectory=i // (length // h), start_step=i*h % length,
            tokens=len(ids), ratio=x.size / len(ids),
            mse=np.mean(err**2), mae=np.mean(abs(err))))
    frame = pd.DataFrame(records)
    total = int(frame.tokens.sum())
    summary = dict(
        horizon=h, vocab_target=vocab, vocab_actual=actual,
        train_windows=len(train), test_windows=len(test), total_tokens=total,
        tokens_per_window=frame.tokens.mean(), tokens_per_step=total/((n-160)*length),
        tokens_per_trajectory=total/(n-160), mean_ratio=frame.ratio.mean(),
        global_ratio=test.size/total, mse=frame.mse.mean(), mae=frame.mae.mean(),
        seed=SEED, scale=SCALE, tokenizers_version=tokenizers.__version__)
    return summary, frame, np.stack(restored).reshape(data[160:].shape)


def plot(v, h):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, df, x, y, title, fmt in [
        (axes[0,0], v, "vocab_target", "tokens_per_window", "Tokens per 50-step chunk", ".3f"),
        (axes[0,1], v, "vocab_target", "vocab_actual", "Learned vocabulary size", ".0f"),
        (axes[1,0], h, "horizon", "tokens_per_step", "Tokens per timestep", ".4f"),
        (axes[1,1], h, "horizon", "mse", "Reconstruction MSE", ".6f"),
    ]:
        is_vocab = x == "vocab_target"
        color = "#185996" if is_vocab else "#007864"
        if is_vocab:
            ax.set_xscale("log", base=2)
        ax.plot(df[x], df[y], "o-", color=color, lw=2)
        ax.set_xticks(df[x], labels=df[x].astype(str))
        ax.minorticks_off()
        ax.set_xlabel("Target vocabulary size" if is_vocab else "Horizon (steps)")
        ax.set_title(title, loc="left", weight="bold")
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=.11, y=.25)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        for a, b in zip(df[x], df[y]):
            ax.annotate(format(b, fmt), (a, b), xytext=(10 if a == 512 or (not is_vocab and a in (10,25)) else 0, 10),
                        textcoords="offset points", ha="center", color=color)
    fig.savefig(OUT / "ablations.png", dpi=240)
    plt.close(fig)


def main():
    data = make_smooth_action_chunks(n=200, horizon=50, action_dim=7, seed=SEED)
    if data.shape != (200, 50, 7):
        raise ValueError(f"Unexpected data shape {data.shape}")
    summaries, details = [], []
    # Reuse the common reference; only 8 distinct fits.
    configs = [(50, v) for v in VOCABS] + [(h, 1024) for h in HORIZONS if h != 50]
    reference = None
    for h, v in configs:
        summary, frame, y = evaluate(data, h, v)
        if h == 50:
            if reference is None:
                reference = y
            np.testing.assert_array_equal(y, reference)
        summaries.append(summary)
        details.append(frame)
    results = pd.DataFrame(summaries)
    vocab = results[results.horizon == 50].sort_values("vocab_target")
    horizon = results[results.vocab_target == 1024].sort_values("horizon")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(details, ignore_index=True).to_csv(OUT / "windows.csv", index=False)
    for name, df in [("vocabulary", vocab), ("horizon", horizon)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
        print("\n", name.upper())
        print(df.iloc[:, :13].round(7).to_string(index=False))
    plot(vocab, horizon)
    print("PASS: exact BPE round trips and identical reconstructions across vocabularies.")
    print("Saved to", OUT)


if __name__ == "__main__":
    main()
