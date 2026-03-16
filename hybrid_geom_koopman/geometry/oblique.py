from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

_EPS = 1e-8


@dataclass(frozen=True)
class ObliqueGeometry:
    name: str = "oblique"

    def _col_norms(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.linalg.norm(x, axis=0, keepdims=True)

    def project_tangent(self, param: jnp.ndarray, grad: jnp.ndarray) -> jnp.ndarray:
        inner = jnp.sum(param * grad, axis=0, keepdims=True)
        return grad - param * inner

    def retract(self, param: jnp.ndarray, tangent_step: jnp.ndarray) -> jnp.ndarray:
        out = param + tangent_step
        return out / jnp.maximum(self._col_norms(out), _EPS)

    def intrinsic_apply(self, param: jnp.ndarray, tangent: jnp.ndarray) -> jnp.ndarray:
        return self.project_tangent(param, tangent)

    def intrinsic_solve(self, param: jnp.ndarray, cotangent: jnp.ndarray) -> jnp.ndarray:
        return self.project_tangent(param, cotangent)

    def constraint_error(self, param: jnp.ndarray) -> jnp.ndarray:
        return jnp.max(jnp.abs(self._col_norms(param) - 1.0))
