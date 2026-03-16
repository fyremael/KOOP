from __future__ import annotations

import argparse
import logging

from .configs.data import DataConfig
from .configs.experiment import ExperimentConfig
from .configs.model import TransformerConfig
from .configs.optimizer import OptimizerConfig
from .data.fineweb import fineweb_tokenizer_vocab_size
from .train.loop import run_experiment, run_experiment_matrix


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run toy hybrid geometric Koopman experiments.")
    parser.add_argument("--variant", choices=("euclidean", "intrinsic", "dual", "hybrid"), default="hybrid")
    parser.add_argument("--all-variants", action="store_true", help="Run the full baseline matrix.")
    parser.add_argument("--steps", type=int, default=20, help="Number of training steps.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--calibration-batch-size", type=int, default=512, help="Held-out calibration batch size.")
    parser.add_argument("--calibration-num-batches", type=int, default=1, help="Number of held-out calibration batches to aggregate.")
    parser.add_argument("--eval-batch-size", type=int, default=64, help="Evaluation batch size.")
    parser.add_argument("--eval-num-batches", type=int, default=1, help="Number of held-out eval batches to aggregate.")
    parser.add_argument("--eval-interval-steps", type=int, default=0, help="Periodic evaluation cadence. 0 disables intermediate eval.")
    parser.add_argument("--checkpoint-every-steps", type=int, default=0, help="Checkpoint cadence. 0 disables checkpointing.")
    parser.add_argument("--max-checkpoints", type=int, default=2, help="Maximum checkpoints to retain per variant.")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None, help="Optional checkpoint path to resume from.")
    parser.add_argument("--seq-len", type=int, default=6, help="Sequence length for the synthetic task.")
    parser.add_argument("--task", choices=("edge_match", "copy_prefix", "causal_lm"), default="edge_match")
    parser.add_argument("--prefix-size", type=int, default=1, help="Prefix length for copy-prefix tasks.")
    parser.add_argument("--dataset-source", choices=("synthetic", "fineweb"), default="synthetic")
    parser.add_argument("--fineweb-name", type=str, default="sample-10BT", help="FineWeb subset name to stream.")
    parser.add_argument("--fineweb-tokenizer", choices=("byte", "gpt2_bpe"), default="byte", help="Tokenizer for streamed FineWeb language modeling.")
    parser.add_argument("--fineweb-cache-dir", type=str, default=None, help="Optional Hugging Face cache directory for FineWeb downloads.")
    parser.add_argument("--fineweb-local-text-path", type=str, default=None, help="Optional local JSONL FineWeb shard. When set, training reads from disk.")
    parser.add_argument("--fineweb-train-skip-docs", type=int, default=0)
    parser.add_argument("--fineweb-calibration-skip-docs", type=int, default=2048)
    parser.add_argument("--fineweb-eval-skip-docs", type=int, default=4096)
    parser.add_argument("--vocab-size", type=int, default=None, help="Override token vocabulary size.")
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--fisher-damping", type=float, default=1e-6)
    parser.add_argument("--hybrid-entropy-weight", type=float, default=0.0)
    parser.add_argument("--hybrid-entropy-schedule", choices=("constant", "linear_warmup"), default="constant")
    parser.add_argument("--hybrid-entropy-warmup-steps", type=int, default=64)
    parser.add_argument("--hybrid-logit-l2-weight", type=float, default=0.0)
    parser.add_argument("--output-dir", type=str, default=None, help="Optional directory for JSONL/CSV summaries.")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved configuration and exit.")
    parser.add_argument("--verbose", action="store_true", help="Enable INFO logging.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    data_config = DataConfig(
        source=args.dataset_source,
        fineweb_name=args.fineweb_name,
        fineweb_tokenizer=args.fineweb_tokenizer,
        fineweb_cache_dir=args.fineweb_cache_dir,
        fineweb_local_text_path=args.fineweb_local_text_path,
        fineweb_train_skip_docs=args.fineweb_train_skip_docs,
        fineweb_calibration_skip_docs=args.fineweb_calibration_skip_docs,
        fineweb_eval_skip_docs=args.fineweb_eval_skip_docs,
    )
    if args.vocab_size is not None:
        model_vocab_size = args.vocab_size
    elif args.dataset_source == "fineweb":
        model_vocab_size = fineweb_tokenizer_vocab_size(data_config)
    elif args.task == "causal_lm":
        model_vocab_size = 257
    else:
        model_vocab_size = 8

    config = ExperimentConfig(
        data=data_config,
        train_steps=args.steps,
        train_batch_size=args.batch_size,
        calibration_batch_size=args.calibration_batch_size,
        calibration_num_batches=args.calibration_num_batches,
        eval_batch_size=args.eval_batch_size,
        eval_num_batches=args.eval_num_batches,
        eval_interval_steps=args.eval_interval_steps,
        checkpoint_every_steps=args.checkpoint_every_steps,
        max_checkpoints=args.max_checkpoints,
        resume_from_checkpoint=args.resume_from_checkpoint,
        output_dir=args.output_dir,
        model=TransformerConfig(
            seq_len=args.seq_len,
            task_name=args.task,
            prefix_size=args.prefix_size,
            vocab_size=model_vocab_size,
            num_classes=model_vocab_size if args.task == "causal_lm" else 2,
        ),
        optimizer=OptimizerConfig(
            variant=args.variant,
            lr=args.lr,
            beta=args.beta,
            fisher_damping=args.fisher_damping,
            hybrid_entropy_weight=args.hybrid_entropy_weight,
            hybrid_entropy_schedule=args.hybrid_entropy_schedule,
            hybrid_entropy_warmup_steps=args.hybrid_entropy_warmup_steps,
            hybrid_logit_l2_weight=args.hybrid_logit_l2_weight,
        ),
    )
    if args.dry_run:
        print(config)
        return

    if args.all_variants:
        results = run_experiment_matrix(config)
        for variant, artifact in results.items():
            print(variant, artifact.eval_metrics["loss"], artifact.eval_metrics["accuracy"])
        return

    artifact = run_experiment(config, args.variant)
    print(artifact.variant, artifact.eval_metrics["loss"], artifact.eval_metrics["accuracy"])


if __name__ == "__main__":
    main()
