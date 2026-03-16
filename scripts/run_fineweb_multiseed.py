from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import logging

from hybrid_geom_koopman.benchmarks.fineweb import default_fineweb_benchmark_config
from hybrid_geom_koopman.benchmarks.multiseed import run_multiseed_fineweb_benchmark
from hybrid_geom_koopman.data.fineweb import fineweb_tokenizer_vocab_size


def _parse_seeds(raw: str) -> tuple[int, ...]:
    return tuple(int(token.strip()) for token in raw.split(",") if token.strip())


def _parse_variants(raw: str) -> tuple[str, ...]:
    return tuple(token.strip() for token in raw.split(",") if token.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a multi-seed FineWeb benchmark matrix.")
    parser.add_argument("--output-dir", type=str, default="runs/fineweb_multiseed")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--embed-dim", type=int, default=8)
    parser.add_argument("--mlp-dim", type=int, default=12)
    parser.add_argument("--num-experts", type=int, default=2)
    parser.add_argument("--variants", type=str, default="euclidean,intrinsic,dual,hybrid")
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--eval-num-batches", type=int, default=4)
    parser.add_argument("--calibration-batch-size", type=int, default=8)
    parser.add_argument("--calibration-num-batches", type=int, default=4)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--max-checkpoints", type=int, default=2)
    parser.add_argument("--fineweb-name", type=str, default="sample-10BT")
    parser.add_argument("--fineweb-tokenizer", choices=("byte", "gpt2_bpe"), default="gpt2_bpe")
    parser.add_argument("--fineweb-cache-dir", type=str, default=None)
    parser.add_argument("--fineweb-local-text-path", type=str, default=None)
    parser.add_argument("--fineweb-train-skip-docs", type=int, default=0)
    parser.add_argument("--fineweb-calibration-skip-docs", type=int, default=2048)
    parser.add_argument("--fineweb-eval-skip-docs", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--fisher-damping", type=float, default=1e-3)
    parser.add_argument("--hybrid-entropy-weight", type=float, default=0.0)
    parser.add_argument("--hybrid-entropy-schedule", choices=("constant", "linear_warmup"), default="constant")
    parser.add_argument("--hybrid-entropy-warmup-steps", type=int, default=64)
    parser.add_argument("--hybrid-logit-l2-weight", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    seeds = _parse_seeds(args.seeds)
    variants = _parse_variants(args.variants)

    base_config = default_fineweb_benchmark_config(output_dir=args.output_dir)
    data_config = replace(
        base_config.data,
        fineweb_name=args.fineweb_name,
        fineweb_tokenizer=args.fineweb_tokenizer,
        fineweb_cache_dir=args.fineweb_cache_dir,
        fineweb_local_text_path=args.fineweb_local_text_path,
        fineweb_train_skip_docs=args.fineweb_train_skip_docs,
        fineweb_calibration_skip_docs=args.fineweb_calibration_skip_docs,
        fineweb_eval_skip_docs=args.fineweb_eval_skip_docs,
    )
    vocab_size = fineweb_tokenizer_vocab_size(data_config)
    config = replace(
        base_config,
        data=data_config,
        model=replace(
            base_config.model,
            seq_len=args.seq_len,
            embed_dim=args.embed_dim,
            mlp_dim=args.mlp_dim,
            num_experts=args.num_experts,
            vocab_size=vocab_size,
            num_classes=vocab_size,
        ),
        optimizer=replace(
            base_config.optimizer,
            lr=args.lr,
            beta=args.beta,
            fisher_damping=args.fisher_damping,
            hybrid_entropy_weight=args.hybrid_entropy_weight,
            hybrid_entropy_schedule=args.hybrid_entropy_schedule,
            hybrid_entropy_warmup_steps=args.hybrid_entropy_warmup_steps,
            hybrid_logit_l2_weight=args.hybrid_logit_l2_weight,
        ),
        train_steps=args.steps,
        train_batch_size=args.batch_size,
        calibration_batch_size=args.calibration_batch_size,
        calibration_num_batches=args.calibration_num_batches,
        eval_batch_size=args.eval_batch_size,
        eval_num_batches=args.eval_num_batches,
        eval_interval_steps=args.eval_interval,
        checkpoint_every_steps=args.checkpoint_every,
        max_checkpoints=args.max_checkpoints,
        output_dir=args.output_dir,
        variants=variants,
    )
    if args.dry_run:
        print(f"seeds={seeds}")
        print(config)
        return

    payload = run_multiseed_fineweb_benchmark(args.output_dir, seeds=seeds, overrides=config)
    for variant, variant_summary in payload["summary"].items():
        raw = variant_summary["raw"]
        scaled = variant_summary["temperature_scaled"]
        print(
            variant,
            f"raw_nll={raw.get('nll_mean', float('nan')):.4f}",
            f"raw_acc={raw.get('accuracy_mean', float('nan')):.4f}",
            f"raw_ece={raw.get('ece_mean', float('nan')):.4f}",
            f"scaled_nll={scaled.get('nll_mean', float('nan')):.4f}",
            f"scaled_ece={scaled.get('ece_mean', float('nan')):.4f}",
        )


if __name__ == "__main__":
    main()
