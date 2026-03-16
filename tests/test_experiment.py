import json
from pathlib import Path
from uuid import uuid4

from hybrid_geom_koopman.configs.diagnostics import DiagnosticsConfig
from hybrid_geom_koopman.configs.experiment import ExperimentConfig
from hybrid_geom_koopman.train.loop import run_experiment


def test_run_experiment_writes_logs_and_summary():
    output_dir = Path("test_artifacts") / f"experiment_{uuid4().hex}"
    config = ExperimentConfig(
        train_steps=6,
        train_batch_size=16,
        eval_batch_size=16,
        output_dir=str(output_dir),
        diagnostics=DiagnosticsConfig(koopman_window=8, logging_frequency=3, feature_lift="affine"),
        eval_interval_steps=3,
        checkpoint_every_steps=3,
        variants=("hybrid",),
    )
    artifact = run_experiment(config, "hybrid")
    variant_dir = output_dir / "hybrid"
    assert artifact.records
    assert artifact.eval_records
    assert "loss" in artifact.eval_metrics
    assert "accuracy" in artifact.eval_metrics
    assert "ece" in artifact.eval_metrics
    assert "brier_score" in artifact.eval_metrics
    assert "counts" in artifact.calibration_metrics
    assert "temperature" in artifact.temperature_scaled_metrics
    assert "ece" in artifact.temperature_scaled_metrics
    assert "counts" in artifact.temperature_scaled_calibration
    assert (variant_dir / "metrics.jsonl").exists()
    assert (variant_dir / "metrics.csv").exists()
    assert (variant_dir / "eval_records.json").exists()
    assert (variant_dir / "summary.json").exists()
    checkpoint_dir = variant_dir / "checkpoints"
    assert checkpoint_dir.exists()
    assert any(checkpoint_dir.glob("checkpoint_step_*.pkl"))
    summary = json.loads((variant_dir / "summary.json").read_text(encoding="utf-8"))
    assert "eval_metrics" in summary
    assert "koopman_metrics" in summary
    assert "calibration_metrics" in summary
    assert "temperature_scaled_metrics" in summary
    assert "temperature_scaled_calibration" in summary
    assert summary["config"]["optimizer"]["variant"] == "hybrid"
    if summary["koopman_metrics"]:
        assert summary["koopman_metrics"]["koopman_top_eig"] >= 0.0
