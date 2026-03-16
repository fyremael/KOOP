from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

_EPS = 1e-8


def stable_softmax(x: jnp.ndarray, axis: int = -1) -> jnp.ndarray:
    x = x - jnp.max(x, axis=axis, keepdims=True)
    ex = jnp.exp(x)
    return ex / jnp.sum(ex, axis=axis, keepdims=True)


@dataclass(frozen=True)
class SimplexDualFlat:
    name: str = "simplex_dualflat"

    def natural_to_expectation(self, xi: jnp.ndarray) -> jnp.ndarray:
        return stable_softmax(xi, axis=-1)

    def expectation_to_natural(self, eta: jnp.ndarray) -> jnp.ndarray:
        eta = jnp.clip(eta, _EPS, 1.0)
        xi = jnp.log(eta)
        return xi - jnp.mean(xi, axis=-1, keepdims=True)

    def mirror_step(self, xi: jnp.ndarray, grad_xi: jnp.ndarray, step_size: float) -> jnp.ndarray:
        eta = self.natural_to_expectation(xi)
        eta_new = jnp.clip(eta * jnp.exp(-step_size * grad_xi), _EPS, jnp.inf)
        eta_new = eta_new / jnp.sum(eta_new, axis=-1, keepdims=True)
        return self.expectation_to_natural(eta_new)

    def bregman_divergence(self, xi_new: jnp.ndarray, xi_old: jnp.ndarray) -> jnp.ndarray:
        p = self.natural_to_expectation(xi_old)
        q = self.natural_to_expectation(xi_new)
        return jnp.sum(p * (jnp.log(jnp.clip(p, _EPS, 1.0)) - jnp.log(jnp.clip(q, _EPS, 1.0))), axis=-1)
