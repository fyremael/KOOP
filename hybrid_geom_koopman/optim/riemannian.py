from __future__ import annotations

from copy import deepcopy
from typing import Any

from ..geometry.registry import GeometryRegistry
from ..utils.tree import get_by_path, set_by_path


def project_all_tangent(params: Any, grads: Any, registry: GeometryRegistry) -> Any:
    out = deepcopy(grads)
    for path, spec in registry.specs.items():
        if spec.group != "geom":
            continue
        geom = registry.geometry_for(path)
        projected = geom.project_tangent(get_by_path(params, path), get_by_path(grads, path))
        set_by_path(out, path, projected)
    return out


def apply_riemannian_updates(params: Any, directions: Any, registry: GeometryRegistry, lr: float) -> Any:
    out = deepcopy(params)
    for path, spec in registry.specs.items():
        if spec.group != "geom":
            continue
        geom = registry.geometry_for(path)
        new_value = geom.retract(get_by_path(params, path), -lr * get_by_path(directions, path))
        set_by_path(out, path, new_value)
    return out
