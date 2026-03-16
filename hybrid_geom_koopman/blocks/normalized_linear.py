from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import jax.numpy as jnp


@dataclass(frozen=True)
class NormalizedLinearConfig:
    use_bias: bool = True


def apply_normalized_linear(params: Dict[str, jnp.ndarray], x: jnp.ndarray) -> jnp.ndarray:
    y = x @ params["weight"]
    if "bias" in params:
        y = y + params["bias"]
    return y
