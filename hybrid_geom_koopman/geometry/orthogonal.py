from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from .stiefel import StiefelGeometry


@dataclass(frozen=True)
class OrthogonalGeometry(StiefelGeometry):
    name: str = "orthogonal"


def householder_matrix(v: jnp.ndarray) -> jnp.ndarray:
    v = v / jnp.maximum(jnp.linalg.norm(v), 1e-8)
    eye = jnp.eye(v.shape[0], dtype=v.dtype)
    return eye - 2.0 * jnp.outer(v, v)


def compose_householder(reflectors: jnp.ndarray) -> jnp.ndarray:
    q = jnp.eye(reflectors.shape[-1], dtype=reflectors.dtype)
    for i in range(reflectors.shape[0]):
        q = householder_matrix(reflectors[i]) @ q
    return q
