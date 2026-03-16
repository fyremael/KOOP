from __future__ import annotations

from typing import Any, Dict

import jax
import jax.numpy as jnp

from ..geometry.registry import GeometryRegistry
from ..utils.tree import get_by_path

OBSERVABLE_NAMES = (
    "loss",
    "nll",
    "phi",
    "reg",
    "grad_norm",
    "step_norm",
    "constraint_error",
    "orthogonality_defect",
    "hypersphere_deviation",
    "fisher_trace",
    "fisher_top_eig_proxy",
    "fisher_log_cond",
    "router_entropy",
    "attention_entropy",
    "head_mixing_energy",
    "collapse_cosine",
)


def geometry_observables(params: Any, registry: GeometryRegistry) -> Dict[str, jnp.ndarray]:
    vals = {}
    total_err = jnp.array(0.0)
    orth_defect = jnp.array(0.0)
    sphere_defect = jnp.array(0.0)
    for path, spec in registry.specs.items():
        if spec.group == "geom":
            geom = registry.geometry_for(path)
            err = geom.constraint_error(get_by_path(params, path))
            total_err = total_err + err
            if spec.geometry in {"orthogonal", "stiefel"}:
                orth_defect = orth_defect + err
            if spec.geometry in {"sphere", "oblique"}:
                sphere_defect = sphere_defect + err
    vals["constraint_error"] = total_err
    vals["orthogonality_defect"] = orth_defect
    vals["hypersphere_deviation"] = sphere_defect
    return vals


def fisher_observables(diag_fisher: Any) -> Dict[str, jnp.ndarray]:
    leaves = jax.tree_util.tree_leaves(diag_fisher)
    flat = jnp.concatenate([jnp.ravel(x) for x in leaves])
    safe_min = jnp.maximum(jnp.min(flat), 1e-8)
    return {
        "fisher_trace": jnp.sum(flat),
        "fisher_top_eig_proxy": jnp.max(flat),
        "fisher_log_cond": jnp.log((jnp.max(flat) + 1e-8) / safe_min),
    }


def make_observable_dict(
    loss_aux: Dict[str, jnp.ndarray],
    model_aux: Dict[str, jnp.ndarray],
    grad_norm: jnp.ndarray,
    step_norm: jnp.ndarray,
    geom_obs: Dict[str, jnp.ndarray],
    fisher_obs: Dict[str, jnp.ndarray],
) -> Dict[str, jnp.ndarray]:
    return {
        "loss": loss_aux["loss"],
        "nll": loss_aux["nll"],
        "phi": loss_aux["phi"],
        "reg": loss_aux["reg"],
        "grad_norm": grad_norm,
        "step_norm": step_norm,
        "constraint_error": geom_obs["constraint_error"],
        "orthogonality_defect": geom_obs["orthogonality_defect"],
        "hypersphere_deviation": geom_obs["hypersphere_deviation"],
        "fisher_trace": fisher_obs["fisher_trace"],
        "fisher_top_eig_proxy": fisher_obs["fisher_top_eig_proxy"],
        "fisher_log_cond": fisher_obs["fisher_log_cond"],
        "router_entropy": model_aux.get("router_entropy", jnp.array(0.0)),
        "attention_entropy": model_aux.get("attention_entropy", jnp.array(0.0)),
        "head_mixing_energy": model_aux.get("head_mixing_energy", jnp.array(0.0)),
        "collapse_cosine": model_aux.get("collapse_cosine", jnp.array(0.0)),
    }


def observable_dict_to_vector(observables: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    return jnp.stack([jnp.asarray(observables[name]) for name in OBSERVABLE_NAMES], axis=0)


def observable_vector_to_dict(vector: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    return {name: vector[idx] for idx, name in enumerate(OBSERVABLE_NAMES)}
