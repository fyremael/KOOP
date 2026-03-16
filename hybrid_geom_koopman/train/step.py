from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

import jax
import jax.numpy as jnp

from ..configs.diagnostics import DiagnosticsConfig
from ..configs.optimizer import OptimizerConfig
from ..koopman.observables import (
    fisher_observables,
    geometry_observables,
    make_observable_dict,
    observable_dict_to_vector,
)
from ..metrics.fisher import DiagonalFisherState, update_diagonal_fisher
from ..metrics.fisher import DiagonalFisherMetric
from ..metrics.hybrid import HybridMetric
from ..metrics.intrinsic import IntrinsicMetric
from ..objectives.composed import ObjectiveConfig, total_objective
from ..optim.hybrid_step import apply_update_variant
from ..optim.riemannian import project_all_tangent
from ..utils.tree import tree_l2_norm


def _variant_code(name: str) -> jnp.ndarray:
    return jnp.array({"euclidean": 0.0, "intrinsic": 1.0, "dual": 2.0, "hybrid": 3.0}[name], dtype=jnp.float32)


def _update_koopman_buffer(buffer: jnp.ndarray, count: jnp.ndarray, vector: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    if buffer.size == 0:
        return buffer, count
    index = jnp.mod(count, buffer.shape[0])
    new_buffer = buffer.at[index].set(vector)
    new_count = jnp.minimum(count + 1, jnp.array(buffer.shape[0], dtype=count.dtype))
    return new_buffer, new_count


def _hybrid_entropy_scale(step: jnp.ndarray, optimizer_config: OptimizerConfig) -> jnp.ndarray:
    if optimizer_config.hybrid_entropy_schedule == "constant":
        return jnp.array(optimizer_config.hybrid_entropy_weight, dtype=jnp.float32)
    if optimizer_config.hybrid_entropy_schedule == "linear_warmup":
        warmup = max(optimizer_config.hybrid_entropy_warmup_steps, 1)
        progress = jnp.minimum((step + 1).astype(jnp.float32) / warmup, 1.0)
        return jnp.array(optimizer_config.hybrid_entropy_weight, dtype=jnp.float32) * progress
    raise ValueError(f"Unsupported hybrid_entropy_schedule '{optimizer_config.hybrid_entropy_schedule}'")


def build_train_step(
    model_apply: Callable[[Any, jnp.ndarray], Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]],
    objective_config: ObjectiveConfig,
    beta: float = 1.0,
    optimizer_config: OptimizerConfig | None = None,
    diagnostics_config: DiagnosticsConfig | None = None,
):
    optimizer_config = optimizer_config or OptimizerConfig(beta=beta)
    diagnostics_config = diagnostics_config or DiagnosticsConfig()

    def train_step(state, batch):
        registry = state.registry
        registry.validate_tree(state.params)
        rng, next_rng = jax.random.split(state.rng)
        hybrid_entropy_scale = _hybrid_entropy_scale(state.step, optimizer_config)

        def loss_fn(params):
            logits, model_aux = model_apply(params, batch["x"])
            total, loss_aux = total_objective(
                logits,
                batch["y"],
                params,
                registry,
                objective_config,
                model_aux=model_aux,
                loss_mask=batch.get("mask"),
            )
            if optimizer_config.variant == "hybrid":
                probs = jax.nn.softmax(logits, axis=-1)
                prediction_entropy = -jnp.mean(
                    jnp.sum(probs * jnp.log(jnp.clip(probs, 1e-8, 1.0)), axis=-1)
                )
                logit_l2 = jnp.mean(jnp.square(logits))
                total = total - hybrid_entropy_scale * prediction_entropy
                total = total + optimizer_config.hybrid_logit_l2_weight * logit_l2
                loss_aux = {
                    **loss_aux,
                    "prediction_entropy": prediction_entropy,
                    "hybrid_entropy_scale": hybrid_entropy_scale,
                    "logit_l2": logit_l2,
                    "train_objective": total,
                }
            else:
                loss_aux = {
                    **loss_aux,
                    "prediction_entropy": jnp.array(0.0),
                    "hybrid_entropy_scale": jnp.array(0.0),
                    "logit_l2": jnp.array(0.0),
                    "train_objective": total,
                }
            aux = {**model_aux, **loss_aux}
            return total, aux

        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        use_geometry = optimizer_config.variant in {"intrinsic", "hybrid"}
        tangent_grads = project_all_tangent(state.params, grads, registry) if use_geometry else grads
        fisher_grads = tangent_grads if optimizer_config.variant == "hybrid" else grads
        fisher_state = update_diagonal_fisher(
            DiagonalFisherState(diag=state.fisher_diag),
            fisher_grads,
            decay=optimizer_config.fisher_decay,
        )
        if optimizer_config.variant == "hybrid":
            hybrid_metric = HybridMetric(
                fisher_provider=DiagonalFisherMetric(fisher_state, damping=optimizer_config.fisher_damping),
                intrinsic_provider=IntrinsicMetric(registry),
                beta=optimizer_config.beta,
            )
            directions = hybrid_metric.solve(state.params, tangent_grads)
        elif optimizer_config.variant == "intrinsic":
            directions = IntrinsicMetric(registry).solve(state.params, tangent_grads)
        else:
            directions = grads
        new_params = apply_update_variant(state.params, directions, registry, state.lr, optimizer_config.variant)
        geom_obs = geometry_observables(new_params, registry)
        fish_obs = fisher_observables(fisher_state.diag)
        step_norm = tree_l2_norm(directions)
        obs = make_observable_dict(aux, aux, tree_l2_norm(tangent_grads), step_norm, geom_obs, fish_obs)
        obs_vector = observable_dict_to_vector(obs)
        new_buffer, new_count = _update_koopman_buffer(state.koopman_buffer, state.koopman_count, obs_vector)
        metric_stats = {
            "variant_code": _variant_code(optimizer_config.variant),
            "effective_damping": jnp.array(optimizer_config.fisher_damping, dtype=jnp.float32),
            "condition_proxy": fish_obs["fisher_log_cond"],
            "solve_residual": jnp.array(0.0, dtype=jnp.float32),
            "logging_frequency": jnp.array(diagnostics_config.logging_frequency, dtype=jnp.float32),
        }
        return state.__class__(
            params=new_params,
            fisher_diag=fisher_state.diag,
            registry=registry,
            lr=state.lr,
            rng=next_rng,
            step=state.step + 1,
            metrics=obs,
            metric_stats=metric_stats,
            koopman_buffer=new_buffer,
            koopman_count=new_count,
            optimizer_aux=state.optimizer_aux,
        )

    return train_step
