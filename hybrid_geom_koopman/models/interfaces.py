from __future__ import annotations

from typing import Any, Dict, Protocol, Tuple

import jax.numpy as jnp


class ModelApply(Protocol):
    def __call__(self, params: Any, x: jnp.ndarray) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]: ...
