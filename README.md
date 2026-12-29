# FAST Action Tokenization - Educational Reimplementation

![Python](https://img.shields.io/badge/Python-3.14-blue)
![Tests](https://img.shields.io/badge/Tests-11%20passed-brightgreen)
![Project](https://img.shields.io/badge/Project-HUST%20Project%201-red)
![Status](https://img.shields.io/badge/Experiments-Completed-brightgreen)

An educational Python reimplementation of the core action-tokenization pipeline inspired by **FAST: Efficient Action Tokenization for Vision-Language-Action Models**.

This project is developed as part of Project 1 at Hanoi University of Science and Technology (HUST).

## 1. Overview

Vision-Language-Action (VLA) models need to represent continuous robot actions as discrete tokens for autoregressive prediction.

A naive scalar discretization approach represents each action value independently, potentially producing long token sequences.

FAST addresses this problem by exploiting the temporal structure of action trajectories through frequency-domain transformation, coefficient quantization, and Byte Pair Encoding (BPE).

The objectives of this project are to:

- Understand the mathematical foundations of FAST.
- Implement an end-to-end action tokenizer and decoder.
- Compare FAST with naive scalar discretization.
- Investigate compression and reconstruction trade-offs.
- Evaluate the effects of quantization scale, vocabulary size, and action horizon.
- Provide reproducible experiments and unit tests.

> **Scope:** This repository evaluates tokenizer mechanics on synthetic smooth action trajectories. It does not reproduce the original paper's robot-policy training experiments or claim real-world robot-control performance.

## 2. Methodology

### Encoding pipeline

```mermaid
flowchart TD
    A["Continuous Action Chunk"] --> B["Quantile Normalization"]
    B --> C["Discrete Cosine Transform"]
    C --> D["Coefficient Quantization"]
    D --> E["Frequency-major Flattening"]
    E --> F["16-bit Integer-to-Byte Mapping"]
    F --> G["Byte Pair Encoding"]
    G --> H["Discrete Action Tokens"]
```

### Decoding pipeline

```mermaid
flowchart TD
    A["Discrete Action Tokens"] --> B["BPE Decoding"]
    B --> C["Byte-to-Integer Mapping"]
    C --> D["Unflattening"]
    D --> E["Dequantization"]
    E --> F["Inverse DCT"]
    F --> G["Inverse Normalization"]
    G --> H["Reconstructed Action Chunk"]
```

### Main components

| Component | Description |
|---|---|
| Quantile Normalization | Per-dimension normalization using training-data quantiles |
| DCT | Transforms action trajectories into frequency-domain coefficients |
| Quantization | Converts continuous coefficients into integers |
| Flattening | Arranges coefficients in frequency-major order |
| Integer Mapping | Represents signed 16-bit coefficients using two byte symbols |
| BPE | Learns recurring coefficient-symbol patterns |
| Decoder | Reconstructs continuous action trajectories |

The normalizer and BPE vocabulary are fitted exclusively on training data.

### 16-bit integer representation

The custom integer BPE implementation supports signed integers in the range:

$$-32768 \leq q \leq 32767$$

Each quantized coefficient is mapped to two byte symbols before BPE encoding.

This design supports a wider coefficient range than the earlier 8-bit implementation and enables experiments with larger quantization scales.

The integer mapping and BPE stages preserve the quantized coefficient sequence exactly in the implemented round-trip tests.

## 3. Repository Structure

```text
FAST-Action-Tokenization/
├── data/
│   └── README.md
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_fast_tokenization.ipynb
├── src/
│   ├── fast/
│   │   ├── normalization.py
│   │   ├── dct.py
│   │   ├── quantization.py
│   │   ├── flattening.py
│   │   ├── bpe.py
│   │   ├── encoder.py
│   │   └── decoder.py
│   ├── baseline/
│   │   └── naive_discretization.py
│   ├── evaluation/
│   │   └── metrics.py
│   └── data_generator.py
├── scripts/
│   ├── run_experiment.py
│   ├── run_scale_ablation.py
│   ├── run_ablations.py
│   └── plot_results.py
├── tests/
│   ├── test_bpe.py
│   ├── test_dct.py
│   ├── test_fast_pipeline.py
│   ├── test_flattening.py
│   └── test_quantization.py
├── results/
│   ├── ablations/
│   ├── figures/
│   ├── metrics.csv
│   ├── comparison_metrics.csv
│   └── scale_ablation.csv
├── report/
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

## 4. Installation

### Clone the repository

```powershell
git clone https://github.com/Phuchoang2k6/FAST-Action-Tokenization.git
cd FAST-Action-Tokenization
```

### Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install -r requirements.txt
```

The reference experimental environment uses Python 3.14.7 on Windows.

Main dependencies include:

- NumPy
- SciPy
- Pandas
- Matplotlib
- Hugging Face Tokenizers
- Pytest

The `requirements-lock.txt` file records the complete reference environment. It may contain platform-specific dependencies.

## 5. Experimental Setup

The dataset consists of synthetic smooth action trajectories generated using sinusoidal functions, linear trends, and Gaussian noise.

No external robot dataset is required.

| Parameter | Value |
|---|---:|
| Total trajectories | 200 |
| Training trajectories | 160 |
| Testing trajectories | 40 |
| Reference action horizon | 50 |
| Action dimensions | 7 |
| Scalar values per reference chunk | 350 |
| Random seed | 42 |
| Quantization scale | 10 |
| BPE target vocabulary size | 1024 |
| Naive discretization bins | 256 |
| Naive discretization range | [-1, 1] |
| Benchmark warm-up runs | 5 |
| Benchmark repetitions | 30 |

Training and testing trajectories are separated before fitting the tokenizer.

### Evaluation metrics

The following metrics are used:

- Mean Squared Error (MSE).
- Mean Absolute Error (MAE).
- Maximum Absolute Error.
- Token Count.
- Compression Ratio.
- Tokens per Timestep.
- Encoding and Decoding Time.

Compression ratio is defined as:

$$CR = \frac{\text{Number of original scalar values}}{\text{Number of tokens}}$$

This is a token-count-based compression metric, not a measurement of actual compressed storage size in bytes.

The experiments distinguish between the mean per-window compression ratio and the global compression ratio.

## 6. Reproducing the Experiments

### Run unit tests

```powershell
python -m pytest -v
```

Reference test result:

```text
11 passed
```

### FAST versus Naive Discretization

```powershell
python -m scripts.run_experiment
```

### Quantization Scale Ablation

```powershell
python -m scripts.run_scale_ablation
```

### Vocabulary Size and Horizon Ablations

```powershell
python -m scripts.run_ablations
```

### Generate comparison and scale figures

```powershell
python -m scripts.plot_results
```

Generated results are stored in the `results/` directory.

## 7. Experimental Results

### 7.1. FAST versus Naive Discretization

Results on 40 held-out synthetic test trajectories:

| Metric | Naive | FAST |
|---|---:|---:|
| Mean tokens per chunk | 350.00 | **54.10** |
| Mean compression ratio | 1.00x | **6.54x** |
| MSE | **0.000026** | 0.000485 |
| MAE | **0.002222** | 0.016613 |
| Encoding time (ms) | **0.052252** | 1.004794 |
| Decoding time (ms) | **0.017463** | 0.462295 |

The reference FAST configuration reduces the number of tokens by **84.54%** compared with naive scalar discretization.

However, FAST introduces higher reconstruction error and additional tokenizer computation.

In this Python implementation, FAST encoding and decoding are approximately 19.23x and 26.47x slower, respectively.

Reported timing values are averages of per-chunk median measurements from the reference benchmark.

#### Token count comparison

![Token Count Comparison](results/figures/naive_vs_fast_tokens.png)

#### Reconstruction error comparison

![MSE Comparison](results/figures/naive_vs_fast_mse.png)

#### Encoding and decoding time

| Encoding | Decoding |
|---|---|
| ![Encoding Time](results/figures/naive_vs_fast_encode_time.png) | ![Decoding Time](results/figures/naive_vs_fast_decode_time.png) |

These results demonstrate a trade-off between token-sequence length, reconstruction accuracy, and tokenizer computation.

They do not establish end-to-end VLA inference speed improvements.

### 7.2. Quantization Scale Ablation

| Scale | Mean tokens | Mean CR | M