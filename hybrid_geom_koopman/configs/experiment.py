from __future__ import annotations

from dataclasses import dataclass

from .data import DataConfig
from .diagnostics import DiagnosticsConfig
from .model import GeometryConfig, TransformerConfig
from .optimizer import OptimizerConfig
from ..objectives.composed import ObjectiveConfig


@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig = DataConfig()
    model: TransformerConfig = TransformerConfig()
    geometry: GeometryConfig = GeometryConfig()
    objective: ObjectiveConfig = ObjectiveConfig()
    optimizer: OptimizerConfig = OptimizerConfig()
    diagnostics: DiagnosticsConfig = DiagnosticsConfig()
    train_steps: int = 20
    train_batch_size: int = 32
    calibration_batch_size: int = 512
    calibration_num_batches: int = 1
    eval_batch_size: int = 64
    eval_num_batches: int = 1
    eval_interval_steps: int = 0
    checkpoint_every_steps: int = 0
    max_checkpoints: int = 2
    resume_from_checkpoint: str | None = None
    seed: int = 0
    output_dir: str | None = None
    variants: tuple[str, ...] = ("euclidean", "intrinsic", "dual", "hybrid")
