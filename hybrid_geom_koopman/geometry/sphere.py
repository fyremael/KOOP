from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

_EPS = 1e-8


@dataclass(frozen=True)
class SphereGeometry:
    name: str = "sphere"

    def project_tangent(self, param: jnp.ndarray, grad: jnp.ndarray) -> jnp.ndarray:
        return grad - jnp.vdot(param, grad).real * param

    def retract(self, param: jnp.ndarray, tangent_step: jnp.ndarray) -> jnp.ndarray:
        out = param + tangent_step
        return out / jnp.maximum(jnp.linalg.norm(out), _EPS)

    def intrinsic_apply(self, param: jnp.ndarray, tangent: jnp.ndarray) -> jnp.ndarray:
        return self.project_tangent(param, tangent)

    def intrinsic_solve(self, param: jnp.ndarray, cotangent: jnp.ndarray) -> jnp.ndarray:
        return self.project_tangent(param, cotangent)

    def constraint_error(self, param: jnp.ndarray) -> jnp.ndarray:
        return jnp.abs(jnp.linalg.norm(param) - 1.0)
