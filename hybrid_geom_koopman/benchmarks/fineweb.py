from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Dict

from ..configs.data import DataConfig
from ..configs.experiment import ExperimentConfig
from ..configs.model import TransformerConfig
from ..configs.optimizer import OptimizerConfig
from ..data.fineweb import fineweb_tokenizer_vocab_size
from ..train.loop import ExperimentArtifact, run_experiment_matrix


def default_fineweb_benchmark_config(output_dir: str | None = None) -> ExperimentConfig:
    data_config = DataConfig(source="fineweb", fineweb_tokenizer="gpt2_bpe")
    vocab_size = fineweb_tokenizer_vocab_size(data_config)
    return ExperimentConfig(
        data=data_config,
        model=TransformerConfig(task_name="causal_lm", vocab_size=vocab_size, seq_len=128, num_classes=vocab_size),
        optimizer=OptimizerConfig(lr=1e-3, beta=0.01, fisher_damping=1e-3),
        train_steps=100,
        train_batch_size=8,
        calibration_batch_size=8,
        calibration_num_batches=4,
        eval_batch_size=8,
        eval_num_batches=4,
        eval_interval_steps=25,
        checkpoint_every_steps=25,
        max_checkpoints=2,
        output_dir=output_dir,
    )


def run_fineweb_benchmark(output_dir: str, overrides: ExperimentConfig | None = None) -> Dict[str, ExperimentArtifact]:
    config = default_fineweb_benchmark_config(output_dir=output_dir) if overrides is None else replace(overrides, output_dir=output_dir)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return run_experiment_matrix(config)
