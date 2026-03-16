from __future__ import annotations

from typing import Any, Dict

import jax.numpy as jnp

from ..configs.diagnostics import DiagnosticsConfig
from ..koopman.edmd import fit_edmd
from ..koopman.observables import OBSERVABLE_NAMES, observable_vector_to_dict
from ..objectives.nll import cross_entropy_loss, cross_entropy_losses
from ..objectives.composed import ObjectiveConfig, total_objective
from .state import TrainState


def _softmax_probs(logits: jnp.ndarray) -> jnp.ndarray:
    logits = logits - jnp.max(logits, axis=-1, keepdims=True)
    exp_logits = jnp.exp(logits)
    return exp_logits / jnp.sum(exp_logits, axis=-1, keepdims=True)


def _weighted_mean(values: jnp.ndarray, weights: jnp.ndarray) -> jnp.ndarray:
    return jnp.sum(values * weights) / jnp.maximum(jnp.sum(weights), 1.0)


def _confidence_histogram(
    confidence: jnp.ndarray,
    correctness: jnp.ndarray,
    num_bins: int,
    weights: jnp.ndarray | None = None,
) -> Dict[str, jnp.ndarray]:
    bin_edges = jnp.linspace(0.0, 1.0, num_bins + 1)
    bin_ids = jnp.clip(jnp.floor(confidence * num_bins).astype(jnp.int32), 0, num_bins - 1)
    bin_weights = jnp.ones_like(confidence, dtype=jnp.float32) if weights is None else weights.astype(jnp.float32)

    counts = jnp.bincount(bin_ids, weights=bin_weights, length=num_bins)
    conf_sums = jnp.bincount(bin_ids, weights=confidence * bin_weights, length=num_bins)
    acc_sums = jnp.bincount(bin_ids, weights=correctness * bin_weights, length=num_bins)
    safe_counts = jnp.maximum(counts, 1.0)

    mean_conf = conf_sums / safe_counts
    mean_acc = acc_sums / safe_counts
    return {
        "bin_edges": bin_edges,
        "counts": counts,
        "mean_confidence": jnp.where(counts > 0, mean_conf, 0.0),
        "mean_accuracy": jnp.where(counts > 0, mean_acc, 0.0),
    }


def _flatten_eval_tensors(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    mask: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray | None]:
    flat_logits = logits.reshape((-1, logits.shape[-1]))
    flat_labels = labels.reshape((-1,))
    flat_mask = mask.reshape((-1,)) if mask is not None else None
    return flat_logits, flat_labels, flat_mask


def evaluate_calibration(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    num_bins: int = 10,
    mask: jnp.ndarray | None = None,
) -> Dict[str, jnp.ndarray]:
    flat_logits, flat_labels, flat_mask = _flatten_eval_tensors(logits, labels, mask)
    probs = _softmax_probs(flat_logits)
    preds = jnp.argmax(probs, axis=-1)
    correctness = (preds == flat_labels).astype(jnp.float32)
    confidence = jnp.max(probs, axis=-1)
    true_class_probs = jnp.take_along_axis(probs, flat_labels[:, None], axis=-1).squeeze(-1)
    losses = jnp.sum(jnp.square(probs), axis=-1) - 2.0 * true_class_probs + 1.0
    sample_weights = jnp.ones_like(correctness, dtype=jnp.float32) if flat_mask is None else flat_mask.astype(jnp.float32)
    brier = _weighted_mean(losses, sample_weights)

    histogram = _confidence_histogram(confidence, correctness, num_bins=num_bins, weights=sample_weights)
    bin_weights = histogram["counts"] / jnp.maximum(jnp.sum(histogram["counts"]), 1)
    ece = jnp.sum(bin_weights * jnp.abs(histogram["mean_accuracy"] - histogram["mean_confidence"]))
    return {
        "brier_score": brier,
        "ece": ece,
        "mean_confidence": _weighted_mean(confidence, sample_weights),
        "confidence_histogram": histogram,
    }


def fit_temperature(
    calibration_logits: jnp.ndarray,
    calibration_labels: jnp.ndarray,
    calibration_mask: jnp.ndarray | None = None,
    min_temperature: float = 0.25,
    max_temperature: float = 4.0,
    num_candidates: int = 81,
) -> jnp.ndarray:
    flat_logits, flat_labels, flat_mask = _flatten_eval_tensors(calibration_logits, calibration_labels, calibration_mask)
    temperatures = jnp.exp(
        jnp.linspace(jnp.log(min_temperature), jnp.log(max_temperature), num_candidates)
    )

    def nll_for_temperature(temp: jnp.ndarray) -> jnp.ndarray:
        return cross_entropy_loss(flat_logits / temp, flat_labels, mask=flat_mask)

    losses = jnp.asarray([nll_for_temperature(temp) for temp in temperatures])
    best_index = jnp.argmin(losses)
    return temperatures[best_index]


def evaluate_with_temperature_scaling(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    calibration_logits: jnp.ndarray,
    calibration_labels: jnp.ndarray,
    num_bins: int = 10,
    mask: jnp.ndarray | None = None,
    calibration_mask: jnp.ndarray | None = None,
) -> Dict[str, Dict[str, jnp.ndarray] | jnp.ndarray]:
    temperature = fit_temperature(calibration_logits, calibration_labels, calibration_mask=calibration_mask)
    scaled_logits = logits / temperature
    preds = jnp.argmax(scaled_logits, axis=-1)
    correct = (preds == labels).astype(jnp.float32)
    if mask is None:
        accuracy = jnp.mean(correct)
    else:
        accuracy = jnp.sum(correct * mask) / jnp.maximum(jnp.sum(mask), 1.0)
    calibration = evaluate_calibration(scaled_logits, labels, num_bins=num_bins, mask=mask)
    return {
        "temperature": temperature,
        "nll": cross_entropy_loss(scaled_logits, labels, mask=mask),
        "accuracy": accuracy,
        "brier_score": calibration["brier_score"],
        "ece": calibration["ece"],
        "mean_confidence": calibration["mean_confidence"],
        "confidence_histogram": calibration["confidence_histogram"],
    }


def evaluate_batch(
    model_apply,
    params: Any,
    batch: Dict[str, jnp.ndarray],
    registry,
    objective_config: ObjectiveConfig,
    diagnostics_config: DiagnosticsConfig | None = None,
) -> Dict[str, Dict[str, jnp.ndarray] | jnp.ndarray]:
    logits, aux = model_apply(params, batch["x"])
    mask = batch.get("mask")
    loss, loss_aux = total_objective(
        logits,
        batch["y"],
        params,
        registry,
        objective_config,
        model_aux=aux,
        loss_mask=mask,
    )
    preds = jnp.argmax(logits, axis=-1)
    correct = (preds == batch["y"]).astype(jnp.float32)
    if mask is None:
        accuracy = jnp.mean(correct)
    else:
        accuracy = jnp.sum(correct * mask) / jnp.maximum(jnp.sum(mask), 1.0)
    calibration = evaluate_calibration(
        logits,
        batch["y"],
        num_bins=(diagnostics_config.calibration_bins if diagnostics_config is not None else 10),
        mask=mask,
    )
    eval_metrics = {
        "loss": loss,
        "accuracy": accuracy,
        "nll": loss_aux["nll"],
        "phi": loss_aux["phi"],
        "reg": loss_aux["reg"],
        "brier_score": calibration["brier_score"],
        "ece": calibration["ece"],
        "mean_confidence": calibration["mean_confidence"],
    }
    if logits.ndim == 3:
        eval_metrics["bits_per_token"] = loss_aux["nll"] / jnp.log(2.0)
        eval_metrics["perplexity"] = jnp.exp(loss_aux["nll"])
        target_byte_count = batch.get("target_byte_count")
        if target_byte_count is not None:
            token_losses = cross_entropy_losses(logits, batch["y"])
            byte_selector = (target_byte_count > 0).astype(token_losses.dtype)
            if mask is not None:
                token_losses = token_losses * mask * byte_selector
                byte_count = jnp.sum(target_byte_count * mask)
            else:
                token_losses = token_losses * byte_selector
                byte_count = jnp.sum(target_byte_count)
            total_nll = jnp.sum(token_losses)
            eval_metrics["bits_per_byte"] = total_nll / jnp.maximum(byte_count, 1.0) / jnp.log(2.0)
    return {"eval_metrics": eval_metrics, "calibration_metrics": calibration["confidence_histogram"]}


def extract_observation_history(state: TrainState) -> jnp.ndarray:
    if state.koopman_buffer.size == 0:
        return state.koopman_buffer
    window = state.koopman_buffer.shape[0]
    total_steps = int(state.step)
    count = min(total_steps, window)
    if total_steps <= window:
        return state.koopman_buffer[:count]
    cursor = total_steps % window
    return jnp.concatenate([state.koopman_buffer[cursor:], state.koopman_buffer[:cursor]], axis=0)


def summarize_latest_observables(state: TrainState) -> Dict[str, jnp.ndarray]:
    if state.koopman_buffer.size == 0 or int(state.koopman_count) == 0:
        return state.metrics
    latest = extract_observation_history(state)[-1]
    return observable_vector_to_dict(latest)


def evaluate_koopman_buffer(state: TrainState, diagnostics_config: DiagnosticsConfig) -> Dict[str, jnp.ndarray]:
    history = extract_observation_history(state)
    if history.shape[0] < 2:
        return {}
    result = fit_edmd(history, ridge=diagnostics_config.ridge, lift=diagnostics_config.feature_lift)
    eig_abs = jnp.nan_to_num(jnp.sort(jnp.abs(result.eigvals))[::-1], nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "koopman_top_eig": eig_abs[0],
        "koopman_second_eig": eig_abs[1] if eig_abs.shape[0] > 1 else eig_abs[0],
        "koopman_dim": jnp.array(result.operator.shape[0], dtype=jnp.float32),
    }
