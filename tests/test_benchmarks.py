from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from hybrid_geom_koopman.benchmarks.fineweb import default_fineweb_benchmark_config, run_fineweb_benchmark
from hybrid_geom_koopman.benchmarks.multiseed import run_multiseed_fineweb_benchmark
from hybrid_geom_koopman.configs.data import DataConfig
from hybrid_geom_koopman.configs.experiment import ExperimentConfig
from hybrid_geom_koopman.configs.model import TransformerConfig


def test_default_fineweb_benchmark_config_has_real_data_defaults():
    config = default_fineweb_benchmark_config(output_dir="runs/test_fineweb")
    assert config.output_dir == "runs/test_fineweb"
    assert config.data.source == "fineweb"
    assert config.data.fineweb_name == "sample-10BT"
    assert config.data.fineweb_tokenizer == "gpt2_bpe"
    assert config.model.task_name == "causal_lm"
    assert config.model.vocab_size == 50257
    assert config.eval_interval_steps > 0
    assert config.checkpoint_every_steps > 0


def test_run_fineweb_benchmark_applies_output_dir_to_override():
    output_dir = Path("test_artifacts") / f"fineweb_override_{uuid4().hex}"
    override = ExperimentConfig(
        data=DataConfig(source="synthetic"),
        model=TransformerConfig(seq_len=6),
        train_steps=1,
        train_batch_size=4,
        calibration_batch_size=4,
        eval_batch_size=4,
        variants=("euclidean",),
        output_dir=None,
    )

    results = run_fineweb_benchmark(str(output_dir), overrides=override)

    assert "euclidean" in results
    assert results["euclidean"].output_dir == str(output_dir / "euclidean")
    assert (output_dir / "euclidean" / "summary.json").exists()


def test_run_fineweb_benchmark_script_dry_run_reflects_tokenizer_defaults():
    result = subprocess.run(
        [sys.executable, "scripts/run_fineweb_benchmark.py", "--dry-run"],
        check=True,
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
    )
    assert "fineweb_tokenizer='gpt2_bpe'" in result.stdout
    assert "vocab_size=50257" in result.stdout


def test_run_fineweb_multiseed_script_dry_run_reflects_model_scale_overrides():
    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_fineweb_multiseed.py",
            "--dry-run",
            "--embed-dim",
            "32",
            "--mlp-dim",
            "64",
            "--num-experts",
            "4",
            "--variants",
            "hybrid,dual",
        ],
        check=True,
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
    )
    assert "embed_dim=32" in result.stdout
    assert "mlp_dim=64" in result.stdout
    assert "num_experts=4" in result.stdout
    assert "variants=('hybrid', 'dual')" in result.stdout


def test_run_fineweb_benchmark_script_dry_run_reflects_local_shard_overrides():
    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_fineweb_benchmark.py",
            "--dry-run",
            "--fineweb-local-text-path",
            "runs/local_fineweb_shard.jsonl",
            "--fineweb-cache-dir",
            "runs/hf_cache",
        ],
        check=True,
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
    )
    assert "fineweb_local_text_path='runs/local_fineweb_shard.jsonl'" in result.stdout
    assert "fineweb_cache_dir='runs/hf_cache'" in result.stdout


def test_run_multiseed_fineweb_benchmark_writes_aggregate_summary():
    output_dir = Path("test_artifacts") / f"fineweb_multiseed_{uuid4().hex}"
    override = ExperimentConfig(
        data=DataConfig(source="synthetic"),
        model=TransformerConfig(seq_len=6),
        train_steps=1,
        train_batch_size=4,
        calibration_batch_size=4,
        eval_batch_size=4,
        variants=("euclidean",),
        output_dir=None,
    )

    payload = run_multiseed_fineweb_benchmark(str(output_dir), seeds=(0, 1), overrides=override)

    assert payload["seeds"] == [0, 1]
    assert "euclidean" in payload["summary"]
    assert "loss_mean" in payload["summary"]["euclidean"]["raw"]
    assert (output_dir / "aggregate_results.json").exists()
