from __future__ import annotations

from typing import Any, Dict

import jax.numpy as jnp

from ..geometry.registry import GeometryRegistry
from ..utils.tree import get_by_path


def orthogonality_defect_penalty(params: Any, registry: GeometryRegistry) -> jnp.ndarray:
    total = jnp.array(0.0)
    for path, spec in registry.specs.items():
        if spec.group != "geom" or spec.geometry not in {"orthogonal", "stiefel"}:
            continue
        geom = registry.geometry_for(path)
        total = total + geom.constraint_error(get_by_path(params, path))
    return total


def hypersphere_norm_penalty(params: Any, registry: GeometryRegistry) -> jnp.ndarray:
    total = jnp.array(0.0)
    for path, spec in registry.specs.items():
        if spec.group != "geom" or spec.geometry not in {"sphere", "oblique"}:
            continue
        geom = registry.geometry_for(path)
        total = total + geom.constraint_error(get_by_path(params, path))
    return total


def router_entropy_target_penalty(model_aux: Dict[str, jnp.ndarray] | None, target: float) -> jnp.ndarray:
    if not model_aux or "router_entropy" not in model_aux:
        return jnp.array(0.0)
    return jnp.square(model_aux["router_entropy"] - target)


def mixer_energy_penalty(model_aux: Dict[str, jnp.ndarray] | None) -> jnp.ndarray:
    if not model_aux or "head_mixing_energy" not in model_aux:
        return jnp.array(0.0)
    return jnp.square(model_aux["head_mixing_energy"])


def geometry_regularizer(
    params: Any,
    registry: GeometryRegistry,
    model_aux: Dict[str, jnp.ndarray] | None = None,
    weight: float = 1e-3,
    router_entropy_target: float = 0.5,
) -> jnp.ndarray:
    total = orthogonality_defect_penalty(params, registry)
    total = total + hypersphere_norm_penalty(params, registry)
    total = total + router_entropy_target_penalty(model_aux, target=router_entropy_target)
    total = total + mixer_energy_penalty(model_aux)
    return weight * total
