from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import jax
import jax.numpy as jnp

@jax.tree_util.register_pytree_node_class
@dataclass
class TrainState:
    params: Any
    fisher_diag: Any
    registry: Any
    lr: float
    rng: jax.Array = field(default_factory=lambda: jax.random.PRNGKey(0))
    step: jnp.ndarray = field(default_factory=lambda: jnp.array(0, dtype=jnp.int32))
    metrics: Dict[str, Any] = field(default_factory=dict)
    metric_stats: Dict[str, Any] = field(default_factory=dict)
    koopman_buffer: jnp.ndarray = field(default_factory=lambda: jnp.zeros((0, 0), dtype=jnp.float32))
    koopman_count: jnp.ndarray = field(default_factory=lambda: jnp.array(0, dtype=jnp.int32))
    optimizer_aux: Dict[str, Any] = field(default_factory=dict)

    def tree_flatten(self):
        children = (
            self.params,
            self.fisher_diag,
            self.rng,
            self.step,
            self.metrics,
            self.metric_stats,
            self.koopman_buffer,
            self.koopman_count,
            self.optimizer_aux,
        )
        aux_data = (self.registry, self.lr)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        registry, lr = aux_data
        (
            params,
            fisher_diag,
            rng,
            step,
            metrics,
            metric_stats,
            koopman_buffer,
            koopman_count,
            optimizer_aux,
        ) = children
        return cls(
            params=params,
            fisher_diag=fisher_diag,
            registry=registry,
            lr=lr,
            rng=rng,
            step=step,
            metrics=metrics,
            metric_stats=metric_stats,
            koopman_buffer=koopman_buffer,
            koopman_count=koopman_count,
            optimizer_aux=optimizer_aux,
        )
