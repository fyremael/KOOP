from __future__ import annotations

from typing import Dict, Tuple

import jax.numpy as jnp

from .normalized_linear import apply_normalized_linear


def gelu(x: jnp.ndarray) -> jnp.ndarray:
    return 0.5 * x * (1.0 + jnp.tanh(jnp.sqrt(2.0 / jnp.pi) * (x + 0.044715 * jnp.power(x, 3))))


def apply_normalized_mlp(
    params: Dict[str, Dict[str, Dict[str, jnp.ndarray]]],
    x: jnp.ndarray,
    router_weights: jnp.ndarray,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    expert_outputs = []
    for name in sorted(params["experts"]):
        expert = params["experts"][name]
        hidden = gelu(apply_normalized_linear(expert["in_proj"], x))
        expert_outputs.append(apply_normalized_linear(expert["out_proj"], hidden))
    stacked = jnp.stack(expert_outputs, axis=-2)
    mixed = jnp.einsum("e,bsed->bsd", router_weights, stacked)
    aux = {
        "router_entropy": -jnp.sum(router_weights * jnp.log(jnp.clip(router_weights, 1e-8, 1.0))),
        "expert_energy": jnp.mean(jnp.square(mixed)),
    }
    return mixed, aux
