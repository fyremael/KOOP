from __future__ import annotations

from typing import Dict, Tuple

import jax
import jax.numpy as jnp

from .normalized_linear import apply_normalized_linear
from .orthomixer import apply_orthomixer


def attention_softmax(scores: jnp.ndarray) -> jnp.ndarray:
    scores = scores - jnp.max(scores, axis=-1, keepdims=True)
    weights = jnp.exp(scores)
    return weights / jnp.sum(weights, axis=-1, keepdims=True)


def apply_normalized_attention(params: Dict[str, Dict[str, jnp.ndarray]], x: jnp.ndarray) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    q = apply_normalized_linear(params["q_proj"], x)
    k = apply_normalized_linear(params["k_proj"], x)
    v = apply_normalized_linear(params["v_proj"], x)
    scores = jnp.einsum("bsd,btd->bst", q, k) / jnp.sqrt(x.shape[-1])
    weights = attention_softmax(scores)
    context = jnp.einsum("bst,btd->bsd", weights, v)
    mixed = apply_orthomixer(params["head_mixer"], context)
    out = apply_normalized_linear(params["o_proj"], mixed)
    entropy = -jnp.mean(jnp.sum(weights * jnp.log(jnp.clip(weights, 1e-8, 1.0)), axis=-1))
    aux = {
        "attention_entropy": entropy,
        "head_mixing_energy": jnp.mean(jnp.square(mixed)),
        "attention_coupling": jnp.mean(jnp.square(weights)),
    }
    return out, aux
