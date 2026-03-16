from __future__ import annotations

from typing import Dict, Tuple

import jax.numpy as jnp

from ..geometry.dualflat import stable_softmax


def router_weights(params: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    return stable_softmax(params["logits"], axis=-1)


def apply_router(params: Dict[str, jnp.ndarray], branches: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    weights = router_weights(params)
    mixed = jnp.einsum("...k,...kd->...d", weights, branches)
    return mixed, weights
