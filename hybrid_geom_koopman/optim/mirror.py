from __future__ import annotations

from copy import deepcopy
from typing import Any

from ..geometry.registry import GeometryRegistry
from ..utils.tree import get_by_path, set_by_path


def apply_dual_updates(params: Any, grads: Any, registry: GeometryRegistry, lr: float) -> Any:
    out = deepcopy(params)
    for path, spec in registry.specs.items():
        if spec.group != "dual":
            continue
        dual = registry.geometry_for(path)
        new_value = dual.mirror_step(get_by_path(params, path), get_by_path(grads, path), lr)
        set_by_path(out, path, new_value)
    return out
