from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any, Dict, Iterable, List, Sequence

from ..configs.experiment import ExperimentConfig
from ..train.loop import ExperimentArtifact
from .fineweb import default_fineweb_benchmark_config, run_fineweb_benchmark


RAW_METRICS = (
    "loss",
    "nll",
    "bits_per_token",
    "bits_per_byte",
    "perplexity",
    "accuracy",
    "brier_score",
    "ece",
    "mean_confidence",
)
SCALED_METRICS = (
    "temperature",
    "nll",
    "accuracy",
    "brier_score",
    "ece",
    "mean_confidence",
)


def _mean(values: Sequence[float]) -> float:
    return float(fmean(values))


def _std(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(pstdev(values))


def _available_metrics(records: Iterable[Dict[str, Any]], candidates: Sequence[str]) -> List[str]:
    seen = set()
    for record in records:
        seen.update(record.keys())
    return [name for name in candidates if name in seen]


def _summarize_metrics(records: List[Dict[str, Any]], metric_names: Sequence[str]) -> Dict[str, float]:
    summary: Dict[str, float] = {}
    for metric_name in metric_names:
        values = [float(record[metric_name]) for record in records if metric_name in record]
        if not values:
            continue
        summary[f"{metric_name}_mean"] = _mean(values)
        summary[f"{metric_name}_std"] = _std(values)
    return summary


def _seed_record(seed: int, variant: str, artifact: ExperimentArtifact) -> Dict[str, Any]:
    return {
        "seed": seed,
        "variant": variant,
        "raw": {key: float(value) for key, value in artifact.eval_metrics.items() if isinstance(value, (int, float))},
        "temperature_scaled": {
            key: float(value) for key, value in artifact.temperature_scaled_metrics.items() if isinstance(value, (int, float))
        },
        "output_dir": artifact.output_dir,
    }


def _variant_summary(seed_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    raw_records = [record["raw"] for record in seed_records]
    scaled_records = [record["temperature_scaled"] for record in seed_records]
    return {
        "raw": _summarize_metrics(raw_records, _available_metrics(raw_records, RAW_METRICS)),
        "temperature_scaled": _summarize_metrics(scaled_records, _available_metrics(scaled_records, SCALED_METRICS)),
        "per_seed": seed_records,
    }


def _hybrid_comparisons(summary: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    if "hybrid" not in summary:
        return {}
    hybrid_raw = summary["hybrid"]["raw"]
    hybrid_scaled = summary["hybrid"]["temperature_scaled"]
    comparisons: Dict[str, Dict[str, float]] = {}
    for variant, variant_summary in summary.items():
        if variant == "hybrid":
            continue
        variant_raw = variant_summary["raw"]
        variant_scaled = variant_summary["temperature_scaled"]
        comparisons[variant] = {
            "raw_nll_mean_minus_hybrid": float(variant_raw.get("nll_mean", 0.0) - hybrid_raw.get("nll_mean", 0.0)),
            "raw_accuracy_mean_minus_hybrid": float(
                variant_raw.get("accuracy_mean", 0.0) - hybrid_raw.get("accuracy_mean", 0.0)
            ),
            "raw_ece_mean_minus_hybrid": float(variant_raw.get("ece_mean", 0.0) - hybrid_raw.get("ece_mean", 0.0)),
            "scaled_nll_mean_minus_hybrid": float(
                variant_scaled.get("nll_mean", 0.0) - hybrid_scaled.get("nll_mean", 0.0)
            ),
            "scaled_accuracy_mean_minus_hybrid": float(
                variant_scaled.get("accuracy_mean", 0.0) - hybrid_scaled.get("accuracy_mean", 0.0)
            ),
            "scaled_ece_mean_minus_hybrid": float(
                variant_scaled.get("ece_mean", 0.0) - hybrid_scaled.get("ece_mean", 0.0)
            ),
        }
    return comparisons


def run_multiseed_fineweb_benchmark(
    output_dir: str,
    seeds: Sequence[int],
    overrides: ExperimentConfig | None = None,
) -> Dict[str, Any]:
    base_config = default_fineweb_benchmark_config(output_dir=output_dir) if overrides is None else replace(overrides, output_dir=output_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    per_variant: Dict[str, List[Dict[str, Any]]] = {variant: [] for variant in base_config.variants}
    for seed in seeds:
        seed_output_dir = out_path / f"seed_{seed:02d}"
        seed_config = replace(base_config, seed=seed, output_dir=str(seed_output_dir))
        artifacts = run_fineweb_benchmark(str(seed_output_dir), overrides=seed_config)
        for variant, artifact in artifacts.items():
            per_variant[variant].append(_seed_record(seed, variant, artifact))

    summary = {variant: _variant_summary(records) for variant, records in per_variant.items()}
    payload = {
        "config": asdict(base_config),
        "seeds": list(seeds),
        "summary": summary,
        "comparisons_vs_hybrid": _hybrid_comparisons(summary),
    }
    (out_path / "aggregate_results.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload
