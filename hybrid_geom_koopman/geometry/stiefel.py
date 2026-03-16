from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp


def _sym(a: jnp.ndarray) -> jnp.ndarray:
    return 0.5 * (a + a.T)


@dataclass(frozen=True)
class StiefelGeometry:
    retraction: str = "qr"
    name: str = "stiefel"

    def project_tangent(self, param: jnp.ndarray, grad: jnp.ndarray) -> jnp.ndarray:
        return grad - param @ _sym(param.T @ grad)

    def retract(self, param: jnp.ndarray, tangent_step: jnp.ndarray) -> jnp.ndarray:
        y = param + tangent_step
        if self.retraction == "polar":
            u, _, vt = jnp.linalg.svd(y, full_matrices=False)
            return u @ vt
        q, r = jnp.linalg.qr(y)
        signs = jnp.sign(jnp.diag(r))
        signs = jnp.where(signs == 0, 1.0, signs)
        return q * signs[None, :]

    def intrinsic_apply(self, param: jnp.ndarray, tangent: jnp.ndarray) -> jnp.ndarray:
        return self.project_tangent(param, tangent)

    def intrinsic_solve(self, param: jnp.ndarray, cotangent: jnp.ndarray) -> jnp.ndarray:
        return self.project_tangent(param, cotangent)

    def constraint_error(self, param: jnp.ndarray) -> jnp.ndarray:
        eye = jnp.eye(param.shape[1], dtype=param.dtype)
        return jnp.max(jnp.abs(param.T @ param - eye))
