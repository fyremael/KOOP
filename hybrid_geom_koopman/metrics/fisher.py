from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from .base import MetricOperator
from ..utils.tree import get_by_path, set_by_path, tree_paths

_EPS = 1e-6


@dataclass
class DiagonalFisherState:
    diag: Any


class DiagonalFisherMetric(MetricOperator):
    def __init__(self, diag_state: DiagonalFisherState, damping: float = 1e-3):
        self.diag_state = diag_state
        self.damping = damping

    def apply(self, params: Any, tangent: Any) -> Any:
        return jax.tree_util.tree_map(lambda d, t: (d + self.damping) * t, self.diag_state.diag, tangent)

    def solve(self, params: Any, cotangent: Any) -> Any:
        return jax.tree_util.tree_map(
            lambda d, c: c / jnp.maximum(d + self.damping, _EPS),
            self.diag_state.diag,
            cotangent,
        )


def update_diagonal_fisher(diag_state: DiagonalFisherState, grads: Any, decay: float = 0.95) -> DiagonalFisherState:
    new_diag = jax.tree_util.tree_map(
        lambda old, g: decay * old + (1.0 - decay) * jnp.square(g),
        diag_state.diag,
        grads,
    )
    return DiagonalFisherState(diag=new_diag)
