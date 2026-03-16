from __future__ import annotations

from typing import Any, Dict

import jax
import jax.numpy as jnp


def quadratic_potential(params: Any, weight: float = 1e-3) -> jnp.ndarray:
    leaves = jax.tree_util.tree_leaves(params)
    if not leaves:
        return jnp.array(0.0)
    total_sq = sum(jnp.sum(jnp.square(x)) for x in leaves)
    total_count = sum(x.size for x in leaves)
    return weight * total_sq / jnp.maximum(float(total_count), 1.0)


def orthogonality_interaction_potential(params: Any, weight: float = 1e-3) -> jnp.ndarray:
    leaves = [leaf for leaf in jax.tree_util.tree_leaves(params) if getattr(leaf, "ndim", 0) == 2]
    if not leaves:
        return jnp.array(0.0)
    penalties = []
    for leaf in leaves:
        # Use the smaller-side Gram matrix so wide classifier heads do not
        # materialize vocab-sized quadratic penalties.
        gram = leaf @ leaf.T if leaf.shape[0] <= leaf.shape[1] else leaf.T @ leaf
        diag = jnp.diag(jnp.diag(gram))
        penalties.append(jnp.mean(jnp.square(gram - diag)))
    return weight * jnp.mean(jnp.stack(penalties))


def entropy_coupling_potential(model_aux: Dict[str, jnp.ndarray] | None, weight: float = 1e-3) -> jnp.ndarray:
    if not model_aux or "router_entropy" not in model_aux or "attention_entropy" not in model_aux:
        return jnp.array(0.0)
    return weight * jnp.square(model_aux["router_entropy"] - model_aux["attention_entropy"])


def composite_potential(params: Any, model_aux: Dict[str, jnp.ndarray] | None = None) -> jnp.ndarray:
    return (
        quadratic_potential(params, weight=1.0)
        + orthogonality_interaction_potential(params, weight=0.1)
        + entropy_coupling_potential(model_aux, weight=0.1)
    )
