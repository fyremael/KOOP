from __future__ import annotations

from typing import Any, Dict

import jax.numpy as jnp

from ..geometry.registry import GeometryRegistry
from ..koopman.observables import geometry_observables


def summarize_geometry(params: Any, registry: GeometryRegistry) -> Dict[str, jnp.ndarray]:
    return geometry_observables(params, registry)
