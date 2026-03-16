from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import jax.numpy as jnp


class Geometry(Protocol):
    name: str

    def project_tangent(self, param: jnp.ndarray, grad: jnp.ndarray) -> jnp.ndarray: ...

    def retract(self, param: jnp.ndarray, tangent_step: jnp.ndarray) -> jnp.ndarray: ...

    def intrinsic_apply(self, param: jnp.ndarray, tangent: jnp.ndarray) -> jnp.ndarray: ...

    def intrinsic_solve(self, param: jnp.ndarray, cotangent: jnp.ndarray) -> jnp.ndarray: ...

    def constraint_error(self, param: jnp.ndarray) -> jnp.ndarray: ...


@dataclass(frozen=True)
class EuclideanGeometry:
    name: str = "euclidean"

    def project_tangent(self, param: jnp.ndarray, grad: jnp.ndarray) -> jnp.ndarray:
        return grad

    def retract(self, param: jnp.ndarray, tangent_step: jnp.ndarray) -> jnp.ndarray:
        return param + tangent_step

    def intrinsic_apply(self, param: jnp.ndarray, tangent: jnp.ndarray) -> jnp.ndarray:
        return tangent

    def intrinsic_solve(self, param: jnp.ndarray, cotangent: jnp.ndarray) -> jnp.ndarray:
        return cotangent

    def constraint_error(self, param: jnp.ndarray) -> jnp.ndarray:
        return jnp.array(0.0, dtype=param.dtype)
