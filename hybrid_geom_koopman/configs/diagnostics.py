from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiagnosticsConfig:
    observable_interval: int = 1
    koopman_window: int = 64
    ridge: float = 1e-6
    feature_lift: str = "affine"
    logging_frequency: int = 5
    calibration_bins: int = 10
    enable_wandb: bool = False
    spectral_alarm_threshold: float = 0.15
