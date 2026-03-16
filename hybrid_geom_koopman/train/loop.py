from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import csv
from functools import partial
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import jax
import jax.numpy as jnp

from ..configs.data import DataConfig
from ..configs.experiment import ExperimentConfig
from ..configs.optimizer import OptimizerConfig
from ..koopman.observables import OBSERVABLE_NAMES
from ..data.fineweb import build_fineweb_stream, build_lm_tokenizer, FineWebStreamConfig, iter_fineweb_lm_batches, skip_lm_batches
from ..models.transformer import (
    build_transformer_registry,
    init_transformer_params,
    make_sequence_classification_batch,
    transformer_forward,
)
from .checkpoint import load_checkpoint, save_checkpoint
from .eval import evaluate_batch, evaluate_koopman_buffer, evaluate_with_temperature_scaling
from .state import TrainState
from .step import build_train_step

LOGGER = logging.getLogger(__name__)


@dataclass
class ExperimentArtifact:
    variant: str
    records: List[Dict[str, float]]
    eval_records: List[Dict[str, Any]]
    eval_metrics: Dict[str, Any]
    koopman_metrics: Dict[str, Any]
    calibration_metrics: Dict[str, Any]
    temperature_scaled_metrics: Dict[str, Any]
    temperature_scaled_calibration: Dict[str, Any]
    output_dir: str | None = None


def _to_float_dict(metrics: Dict[str, jnp.ndarray], step: int) -> Dict[str, float]:
    out = {"step": float(step)}
    for key, value in metrics.items():
        out[key] = float(value)
    return out


def _ensure_output_dir(base: str | None, variant: str) -> Path | None:
    if base is None:
        return None
    path = Path(base) / variant
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_records_jsonl(path: Path, records: List[Dict[str, float]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def _write_records_csv(path: Path, records: List[Dict[str, float]]) -> None:
    if not records:
        return
    fieldnames = list(records[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(_to_python(payload), indent=2, sort_keys=True), encoding="utf-8")


def _to_python(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _to_python(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_python(item) for item in value]
    if isinstance(value, jnp.ndarray):
        if value.ndim == 0:
            return float(value)
        return value.tolist()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def _synthetic_batch_sources(config: ExperimentConfig, key_train: jax.Array, key_calib: jax.Array, key_eval: jax.Array):
    train_batch = make_sequence_classification_batch(key_train, config.model, config.train_batch_size)
    calibration_batch = make_sequence_classification_batch(key_calib, config.model, config.calibration_batch_size)
    eval_batch = make_sequence_classification_batch(key_eval, config.model, config.eval_batch_size)

    def train_batches():
        while True:
            yield train_batch

    return train_batches(), calibration_batch, eval_batch


def _concat_batches(batches: List[Dict[str, jnp.ndarray]]) -> Dict[str, jnp.ndarray]:
    keys = batches[0].keys()
    return {key: jnp.concatenate([batch[key] for batch in batches], axis=0) for key in keys}


def _collect_batches(iterator, num_batches: int) -> Dict[str, jnp.ndarray]:
    batches = [next(iterator) for _ in range(max(num_batches, 1))]
    if len(batches) == 1:
        return batches[0]
    return _concat_batches(batches)


def _fineweb_batch_sources(config: ExperimentConfig, train_skip_batches: int = 0):
    if config.model.task_name != "causal_lm":
        raise ValueError("FineWeb streaming currently requires model.task_name='causal_lm'")
    tokenizer = build_lm_tokenizer(config.data)
    if config.model.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"FineWeb tokenizer '{tokenizer.name}' expects vocab_size={tokenizer.vocab_size}, got {config.model.vocab_size}"
        )

    def make_stream(skip_docs: int):
        return build_fineweb_stream(
            FineWebStreamConfig(
                dataset_id=config.data.fineweb_dataset_id,
                name=config.data.fineweb_name,
                split=config.data.fineweb_split,
                text_field=config.data.fineweb_text_field,
                streaming=config.data.fineweb_streaming,
                cache_dir=config.data.fineweb_cache_dir,
                local_text_path=config.data.fineweb_local_text_path,
                skip_docs=skip_docs,
            )
        )

    train_iter = iter_fineweb_lm_batches(
        make_stream(config.data.fineweb_train_skip_docs),
        tokenizer=tokenizer,
        batch_size=config.train_batch_size,
        seq_len=config.model.seq_len,
        text_field=config.data.fineweb_text_field,
    )
    if train_skip_batches > 0:
        train_iter = skip_lm_batches(train_iter, train_skip_batches)
    calibration_iter = iter_fineweb_lm_batches(
        make_stream(config.data.fineweb_calibration_skip_docs),
        tokenizer=tokenizer,
        batch_size=config.calibration_batch_size,
        seq_len=config.model.seq_len,
        text_field=config.data.fineweb_text_field,
    )
    eval_iter = iter_fineweb_lm_batches(
        make_stream(config.data.fineweb_eval_skip_docs),
        tokenizer=tokenizer,
        batch_size=config.eval_batch_size,
        seq_len=config.model.seq_len,
        text_field=config.data.fineweb_text_field,
    )
    return (
        train_iter,
        _collect_batches(calibration_iter, config.calibration_num_batches),
        _collect_batches(eval_iter, config.eval_num_batches),
    )


def _checkpoint_path(base_dir: Path, step: int) -> Path:
    return base_dir / f"checkpoint_step_{step:08d}.pkl"


def _prune_checkpoints(base_dir: Path, max_checkpoints: int) -> None:
    checkpoints = sorted(base_dir.glob("checkpoint_step_*.pkl"))
    if max_checkpoints <= 0 or len(checkpoints) <= max_checkpoints:
        return
    for old_path in checkpoints[:-max_checkpoints]:
        old_path.unlink(missing_ok=True)


def _evaluate_and_scale(model_apply, state, eval_batch, calibration_batch, registry, config: ExperimentConfig):
    eval_payload = evaluate_batch(
        model_apply,
        state.params,
        eval_batch,
        registry,
        config.objective,
        diagnostics_config=config.diagnostics,
    )
    eval_metrics = _to_python(eval_payload["eval_metrics"])
    calibration_metrics = _to_python(eval_payload["calibration_metrics"])
    eval_logits, _ = model_apply(state.params, eval_batch["x"])
    calibration_logits, _ = model_apply(state.params, calibration_batch["x"])
    temperature_payload = evaluate_with_temperature_scaling(
        eval_logits,
        eval_batch["y"],
        calibration_logits,
        calibration_batch["y"],
        num_bins=config.diagnostics.calibration_bins,
        mask=eval_batch.get("mask"),
        calibration_mask=calibration_batch.get("mask"),
    )
    temperature_scaled_metrics = _to_python({
        "temperature": temperature_payload["temperature"],
        "nll": temperature_payload["nll"],
        "accuracy": temperature_payload["accuracy"],
        "brier_score": temperature_payload["brier_score"],
        "ece": temperature_payload["ece"],
        "mean_confidence": temperature_payload["mean_confidence"],
    })
    temperature_scaled_calibration = _to_python(temperature_payload["confidence_histogram"])
    return eval_metrics, calibration_metrics, temperature_scaled_metrics, temperature_scaled_calibration


def _write_summary(
    path: Path,
    config: ExperimentConfig,
    eval_metrics: Dict[str, Any],
    koopman_metrics: Dict[str, Any],
    calibration_metrics: Dict[str, Any],
    temperature_scaled_metrics: Dict[str, Any],
    temperature_scaled_calibration: Dict[str, Any],
) -> None:
    summary = {
        "config": asdict(config),
        "eval_metrics": _to_python(eval_metrics),
        "koopman_metrics": _to_python(koopman_metrics),
        "calibration_metrics": _to_python(calibration_metrics),
        "temperature_scaled_metrics": _to_python(temperature_scaled_metrics),
        "temperature_scaled_calibration": _to_python(temperature_scaled_calibration),
    }
    path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def run_experiment(config: ExperimentConfig, variant: str) -> ExperimentArtifact:
    key = jax.random.PRNGKey(config.seed)
    key_init, key_train, key_calib, key_eval = jax.random.split(key, 4)
    registry = build_transformer_registry(config.model, config.geometry)
    step_config = OptimizerConfig(
        variant=variant,
        euclidean_optimizer=config.optimizer.euclidean_optimizer,
        lr=config.optimizer.lr,
        beta=config.optimizer.beta,
        hybrid_entropy_weight=config.optimizer.hybrid_entropy_weight,
        hybrid_entropy_schedule=config.optimizer.hybrid_entropy_schedule,
        hybrid_entropy_warmup_steps=config.optimizer.hybrid_entropy_warmup_steps,
        hybrid_logit_l2_weight=config.optimizer.hybrid_logit_l2_weight,
        fisher_decay=config.optimizer.fisher_decay,
        fisher_damping=config.optimizer.fisher_damping,
        fisher_approximation=config.optimizer.fisher_approximation,
        cg_max_iter=config.optimizer.cg_max_iter,
        solve_tolerance=config.optimizer.solve_tolerance,
    )
    variant_config = replace(config, optimizer=step_config)
    model_apply = partial(transformer_forward, config=config.model)
    step_fn = jax.jit(build_train_step(model_apply, config.objective, optimizer_config=step_config, diagnostics_config=config.diagnostics))

    output_dir = _ensure_output_dir(config.output_dir, variant)
    checkpoint_dir = (output_dir / "checkpoints") if output_dir is not None else None
    eval_records: List[Dict[str, Any]] = []

    if config.resume_from_checkpoint is not None:
        state, metadata = load_checkpoint(config.resume_from_checkpoint)
        consumed_train_batches = int(metadata.get("consumed_train_batches", int(state.step)))
    else:
        params = init_transformer_params(key_init, config.model)
        fisher_diag = jax.tree_util.tree_map(lambda x: jnp.ones_like(x), params)
        koopman_buffer = jnp.zeros((config.diagnostics.koopman_window, len(OBSERVABLE_NAMES)), dtype=jnp.float32)
        state = TrainState(
            params=params,
            fisher_diag=fisher_diag,
            registry=registry,
            lr=config.optimizer.lr,
            rng=key_train,
            koopman_buffer=koopman_buffer,
        )
        consumed_train_batches = 0

    if config.data.source == "fineweb":
        train_batches, calibration_batch, eval_batch = _fineweb_batch_sources(config, train_skip_batches=consumed_train_batches)
    else:
        train_batches, calibration_batch, eval_batch = _synthetic_batch_sources(config, key_train, key_calib, key_eval)

    records: List[Dict[str, float]] = []
    start_step = int(state.step)
    for _ in range(start_step, config.train_steps):
        train_batch = next(train_batches)
        state = step_fn(state, train_batch)
        step_value = int(state.step)
        consumed_train_batches += 1
        if step_value % config.diagnostics.logging_frequency == 0 or step_value == config.train_steps:
            record = _to_float_dict(state.metrics, step=step_value)
            record["variant"] = variant
            records.append(record)
            LOGGER.info("%s step=%d loss=%.4f accuracy_proxy=%.4f", variant, step_value, record["loss"], 1.0 - record["nll"])
        if config.eval_interval_steps > 0 and (step_value % config.eval_interval_steps == 0 or step_value == config.train_steps):
            eval_metrics, calibration_metrics, temperature_scaled_metrics, temperature_scaled_calibration = _evaluate_and_scale(
                model_apply,
                state,
                eval_batch,
                calibration_batch,
                registry,
                config,
            )
            eval_record = {
                "step": step_value,
                "variant": variant,
                "eval_metrics": eval_metrics,
                "temperature_scaled_metrics": temperature_scaled_metrics,
            }
            eval_records.append(eval_record)
            if output_dir is not None:
                _write_json(output_dir / "eval_records.json", eval_records)
        if checkpoint_dir is not None and config.checkpoint_every_steps > 0 and (step_value % config.checkpoint_every_steps == 0 or step_value == config.train_steps):
            checkpoint_path = _checkpoint_path(checkpoint_dir, step_value)
            save_checkpoint(
                checkpoint_path,
                state,
                metadata={"variant": variant, "consumed_train_batches": consumed_train_batches},
            )
            _prune_checkpoints(checkpoint_dir, config.max_checkpoints)

    eval_metrics, calibration_metrics, temperature_scaled_metrics, temperature_scaled_calibration = _evaluate_and_scale(
        model_apply,
        state,
        eval_batch,
        calibration_batch,
        registry,
        config,
    )
    koopman_metrics = {key: float(value) for key, value in evaluate_koopman_buffer(state, config.diagnostics).items()}
    if output_dir is not None:
        _write_records_jsonl(output_dir / "metrics.jsonl", records)
        _write_records_csv(output_dir / "metrics.csv", records)
        if eval_records:
            _write_json(output_dir / "eval_records.json", eval_records)
        _write_summary(
            output_dir / "summary.json",
            variant_config,
            eval_metrics,
            koopman_metrics,
            calibration_metrics,
            temperature_scaled_metrics,
            temperature_scaled_calibration,
        )

    return ExperimentArtifact(
        variant=variant,
        records=records,
        eval_records=eval_records,
        eval_metrics=eval_metrics,
        koopman_metrics=koopman_metrics,
        calibration_metrics=calibration_metrics,
        temperature_scaled_metrics=temperature_scaled_metrics,
        temperature_scaled_calibration=temperature_scaled_calibration,
        output_dir=str(output_dir) if output_dir is not None else None,
    )


def run_experiment_matrix(config: ExperimentConfig) -> Dict[str, ExperimentArtifact]:
    return {variant: run_experiment(config, variant) for variant in config.variants}
