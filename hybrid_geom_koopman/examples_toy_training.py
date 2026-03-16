from __future__ import annotations

from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hybrid_geom_koopman.configs.experiment import ExperimentConfig
from hybrid_geom_koopman.train.loop import run_experiment_matrix


def main() -> None:
    config = ExperimentConfig(train_steps=8, train_batch_size=16, output_dir="runs/example")
    results = run_experiment_matrix(config)
    for variant, artifact in results.items():
        print(variant, artifact.eval_metrics["loss"], artifact.eval_metrics["accuracy"])


if __name__ == "__main__":
    main()
