from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import jax.numpy as jnp

from .nll import cross_entropy_loss
from .potentials import composite_potential
from .regularizers import geometry_regularizer
from ..geometry.registry import GeometryRegistry


@dataclass(frozen=True)
class ObjectiveConfig:
    lambda_phi: float = 1e-4
    mu_reg: float = 1e-3
    router_entropy_target: float = 0.5


def total_objective(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    params: Any,
    registry: GeometryRegistry,
    config: ObjectiveConfig,
    model_aux: Dict[str, jnp.ndarray] | None = None,
    loss_mask: jnp.ndarray | None = None,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    nll = cross_entropy_loss(logits, labels, mask=loss_mask)
    phi = composite_potential(params, model_aux)
    reg = geometry_regularizer(
        params,
        registry,
        model_aux=model_aux,
        weight=1.0,
        router_entropy_target=config.router_entropy_target,
    )
    total = nll + config.lambda_phi * phi + config.mu_reg * reg
    aux = {"nll": nll, "phi": phi, "reg": reg, "loss": total}
    return total, aux
