from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp


@dataclass
class EDMDResult:
    lifted_x: jnp.ndarray
    lifted_y: jnp.ndarray
    gram: jnp.ndarray
    advance: jnp.ndarray
    operator: jnp.ndarray
    eigvals: jnp.ndarray


def lift_observations(observations: jnp.ndarray, lift: str = "identity") -> jnp.ndarray:
    if lift == "identity":
        return observations
    if lift == "affine":
        ones = jnp.ones((observations.shape[0], 1), dtype=observations.dtype)
        return jnp.concatenate([observations, ones], axis=-1)
    if lift == "quadratic":
        squared = jnp.square(observations)
        ones = jnp.ones((observations.shape[0], 1), dtype=observations.dtype)
        return jnp.concatenate([observations, squared, ones], axis=-1)
    raise ValueError(f"Unsupported EDMD lift '{lift}'")


def fit_edmd(observations: jnp.ndarray, ridge: float = 1e-6, lift: str = "identity") -> EDMDResult:
    if observations.shape[0] < 2:
        raise ValueError("Need at least two observations for EDMD")
    lifted = lift_observations(observations, lift=lift)
    x = lifted[:-1]
    y = lifted[1:]
    gram = x.T @ x + ridge * jnp.eye(x.shape[1], dtype=x.dtype)
    advance = x.T @ y
    operator = jnp.linalg.solve(gram, advance)
    eigvals = jnp.linalg.eigvals(operator)
    return EDMDResult(lifted_x=x, lifted_y=y, gram=gram, advance=advance, operator=operator, eigvals=eigvals)
