# FAST Action Tokenization — Educational Reimplementation

A research-oriented Python reimplementation of the core FAST action-tokenization
pipeline: DCT, coefficient quantization, frequency-major flattening, and BPE.

> Scope: this repository validates the tokenizer mechanics on synthetic smooth
> action trajectories. It does not reproduce the paper's robot-policy training
> experiments or claim robot-control performance.

## Pipeline

`Action chunks -> optional quantile normalization -> DCT -> scale & round -> flatten -> BPE tokens`

Decoding reverses the process. The BPE vocabulary is fitted on training chunks
only. Test chunks are not used to fit the tokenizer.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run tests

```powershell
python -m pytest -q
```

## Run synthetic experiment

```powershell
python scripts/run_experiment.py
```

The script writes `results/metrics.csv`.

## Main modules

- `src/fast/normalization.py`: per-dimension quantile normalization.
- `src/fast/dct.py`: orthonormal DCT-II and inverse.
- `src/fast/quantization.py`: scale-and-round coefficient quantization.
- `src/fast/flattening.py`: frequency-major flattening.
- `src/fast/bpe.py`: BPE over shifted integer coefficient symbols.
- `src/fast/encoder.py`, `decoder.py`: end-to-end pipeline.
- `src/baseline/naive_discretization.py`: uniform scalar-binning baseline.
- `src/evaluation/metrics.py`: reconstruction and compression metrics.

## Important implementation notes

The official FAST processor recommends pre-normalized action chunks and uses
DCT along the time axis, scale-and-round quantization, flattening, and BPE.
Normalization is kept as a separate optional stage here so that it is explicit
and can be fitted on training data only.

This educational implementation uses fixed-size chunks and a fitted BPE
vocabulary. Validate its serialization and numerical behavior against the
official processor before claiming exact bit-for-bit compatibility.

## References

- Pertsch et al., *FAST: Efficient Action Tokenization for Vision-Language-Action Models*:
  https://arxiv.org/abs/2501.09747
- Official FAST tokenizer: https://huggingface.co/physical-intelligence/fast
- Official processor source: https://huggingface.co/physical-intelligence/fast/blob/main/processing_action_tokenizer.py

## License

This project is an educational reimplementation. Add an appropriate license
before redistributing the repository.
