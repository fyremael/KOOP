from __future__ import annotations

from typing import Any, Dict

import jax.numpy as jnp

from ..koopman.observables import fisher_observables


def summarize_fisher(diag_fisher: Any) -> Dict[str, jnp.ndarray]:
    return fisher_observables(diag_fisher)
