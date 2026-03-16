from __future__ import annotations

from typing import Dict

import jax.numpy as jnp


def apply_orthomixer(params: Dict[str, jnp.ndarray], x: jnp.ndarray) -> jnp.ndarray:
    return x @ params["matrix"]
