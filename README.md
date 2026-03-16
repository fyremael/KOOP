# Hybrid Geometric–Koopman Framework

## What this is

This repository implements a JAX-first prototype of the hybrid geometric training framework specified in [SPEC.md](/F:/_codex/KOOP/SPEC.md). It now includes:

- constrained geometric updates for oblique and orthogonal blocks;
- dual-flat mirror updates for simplex router parameters;
- diagonal Fisher plus intrinsic hybrid metric solves;
- ordered observable buffering plus EDMD lifts for Koopman analysis;
- a small normalized transformer-style sequence classifier with attention, expert MLP routing, and baseline ablations.

## Why it matters

The package treats optimization and instrumentation as a single system. The train step preserves declared geometry where requested, keeps probabilistic blocks in a valid simplex geometry, and emits observable traces that can be turned into Koopman summaries instead of relying on scalar loss alone.

## How to run / use it

Install dependencies and run the test suite:

```bash
python -m pip install -e .
python -m pytest
```

Run a single toy experiment:

```bash
python -m hybrid_geom_koopman --variant hybrid --steps 20 --batch-size 32 --output-dir runs/demo
```

Run the baseline matrix:

```bash
python -m hybrid_geom_koopman --all-variants --steps 20 --batch-size 32 --output-dir runs/matrix
```

Run a real-data FineWeb streaming smoke with the local GPT-2 BPE path:

```bash
python -m hybrid_geom_koopman --dataset-source fineweb --task causal_lm --fineweb-tokenizer gpt2_bpe --seq-len 64 --batch-size 2 --calibration-batch-size 2 --eval-batch-size 2 --steps 1 --variant euclidean --fineweb-name sample-10BT --output-dir runs/fineweb_smoke_gpt2
```

Run the 4-variant FineWeb benchmark with the local GPT-2 BPE path:

```bash
python -m hybrid_geom_koopman --all-variants --dataset-source fineweb --task causal_lm --fineweb-tokenizer gpt2_bpe --steps 100 --batch-size 8 --seq-len 128 --eval-interval-steps 25 --checkpoint-every-steps 25 --output-dir runs/fineweb_benchmark_gpt2
```

Build the slim Colab bundle and open the A100 notebook:

```bash
python scripts/build_colab_bundle.py --output-path notebooks/KOOP_colab_bundle.zip
```

The Colab notebook is [notebooks/fineweb_a100_scaleup.ipynb](/F:/_codex/KOOP/notebooks/fineweb_a100_scaleup.ipynb). Upload [notebooks/KOOP_colab_bundle.zip](/F:/_codex/KOOP/notebooks/KOOP_colab_bundle.zip) to Colab or Google Drive, then run the notebook to materialize a local FineWeb shard and launch the larger A100 benchmark.

Run the original byte tokenizer as a control baseline:

```bash
python -m hybrid_geom_koopman --dataset-source fineweb --task causal_lm --fineweb-tokenizer byte --vocab-size 257 --steps 1 --variant euclidean --output-dir runs/fineweb_smoke_byte
```

Resume a FineWeb variant from a saved checkpoint:

```bash
python -m hybrid_geom_koopman --dataset-source fineweb --task causal_lm --fineweb-tokenizer gpt2_bpe --resume-from-checkpoint runs/fineweb_benchmark_gpt2/euclidean/checkpoints/checkpoint_step_00000025.pkl --steps 100 --variant euclidean --output-dir runs/fineweb_resume_gpt2
```

Use `--dry-run` to print the resolved configuration without writing files. Use `--verbose` to emit per-interval logging.

## Validation plan

The validation path is:

1. `pytest` for geometry, dual-flat, metric, Koopman, train-step, and experiment-runner coverage.
2. `python -m hybrid_geom_koopman --all-variants ...` to confirm the four baseline variants execute without code edits.
3. Inspect `metrics.jsonl`, `metrics.csv`, and `summary.json` in each variant output directory for loss, geometry, Fisher, entropy, and Koopman fields.

## Known failure modes

The current metric layer is intentionally conservative: only diagonal Fisher is implemented, and the hybrid solve is a lightweight blockwise composition rather than a dense joint solve. The toy transformer is small and intended for instrumentation coverage, not benchmark accuracy. Long runs can still require tuning of `lr`, `beta`, and Fisher damping for cleaner convergence. FineWeb streaming on Windows is functional but noisy: unauthenticated Hugging Face access is slower, repeated HTTP range requests are common, and setting `HF_TOKEN` is recommended for longer runs. The byte tokenizer remains available as a control, but the vendored GPT-2 BPE path is the better default for real-language-model comparisons.

## Next steps

High-leverage follow-ons are:

- add block-diagonal and low-rank-plus-diagonal Fisher providers;
- expose more explicit attention and representation diagnostics through dedicated modules;
- add more pretrained tokenizer options and tokenizer-aware evaluation summaries beyond the current byte and local GPT-2 BPE paths.

## Repro checklist

- Seeded initialization and synthetic data generation are configuration-driven.
- Train/eval summaries are written as JSON/CSV artifacts when `--output-dir` is set.
- The experiment matrix is launchable from CLI flags without editing source.
