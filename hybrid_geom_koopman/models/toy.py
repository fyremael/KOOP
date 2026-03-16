from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp

from ..blocks.normalized_linear import apply_normalized_linear
from ..blocks.orthomixer import apply_orthomixer
from ..blocks.router import router_weights


@dataclass(frozen=True)
class ToyModelConfig:
    input_dim: int = 4
    hidden_dim: int = 4
    num_classes: int = 2


def init_toy_params(key: jax.Array, config: ToyModelConfig) -> Dict[str, Any]:
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    branch1 = jax.random.normal(k1, (config.input_dim, config.hidden_dim))
    branch1 = branch1 / jnp.maximum(jnp.linalg.norm(branch1, axis=0, keepdims=True), 1e-8)
    branch2 = jax.random.normal(k2, (config.input_dim, config.hidden_dim))
    branch2 = branch2 / jnp.maximum(jnp.linalg.norm(branch2, axis=0, keepdims=True), 1e-8)
    q, _ = jnp.linalg.qr(jax.random.normal(k3, (config.hidden_dim, config.hidden_dim)))
    clf = jax.random.normal(k4, (config.hidden_dim, config.num_classes))
    clf = clf / jnp.maximum(jnp.linalg.norm(clf, axis=0, keepdims=True), 1e-8)
    return {
        "branch1": {"weight": branch1, "bias": jnp.zeros((config.hidden_dim,))},
        "branch2": {"weight": branch2, "bias": jnp.zeros((config.hidden_dim,))},
        "router": {"logits": jnp.zeros((config.hidden_dim, 2))},
        "mixer": {"matrix": q},
        "classifier": {"weight": clf, "bias": jnp.zeros((config.num_classes,))},
    }


def toy_forward(params: Dict[str, Any], x: jnp.ndarray) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    h1 = jnp.tanh(apply_normalized_linear(params["branch1"], x))
    h2 = jnp.tanh(apply_normalized_linear(params["branch2"], x))
    branches = jnp.stack([h1, h2], axis=-2)
    weights = router_weights(params["router"])  # [hidden, 2]
    branch_by_hidden = jnp.transpose(branches, (0, 2, 1))
    mixed = jnp.sum(branch_by_hidden * weights[None, :, :], axis=-1)
    mixed = apply_orthomixer(params["mixer"], mixed)
    logits = apply_normalized_linear(params["classifier"], mixed)
    aux = {
        "router_weights": weights,
        "mixed_norm": jnp.mean(jnp.linalg.norm(mixed, axis=-1)),
        "attention_entropy": -jnp.mean(jnp.sum(weights * jnp.log(jnp.clip(weights, 1e-8, 1.0)), axis=-1)),
    }
    return logits, aux
