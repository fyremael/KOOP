from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OptimizerConfig:
    variant: str = "hybrid"
    euclidean_optimizer: str = "sgd"
    lr: float = 1e-2
    beta: float = 0.25
    hybrid_entropy_weight: float = 0.0
    hybrid_entropy_schedule: str = "constant"
    hybrid_entropy_warmup_steps: int = 64
    hybrid_logit_l2_weight: float = 0.0
    fisher_decay: float = 0.95
    fisher_damping: float = 1e-6
    fisher_approximation: str = "diagonal"
    cg_max_iter: int = 8
    solve_tolerance: float = 1e-5
