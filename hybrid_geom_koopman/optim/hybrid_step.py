from __future__ import annotations

from copy import deepcopy
from typing import Any

from ..geometry.registry import GeometryRegistry
from ..optim.mirror import apply_dual_updates
from ..optim.riemannian import apply_riemannian_updates
from ..utils.tree import get_by_path, set_by_path


def apply_euclidean_updates(params: Any, directions: Any, registry: GeometryRegistry, lr: float) -> Any:
    return apply_selected_euclidean_updates(params, directions, registry, lr, {"euc"})


def apply_selected_euclidean_updates(
    params: Any,
    directions: Any,
    registry: GeometryRegistry,
    lr: float,
    groups: set[str] | None,
) -> Any:
    out = deepcopy(params)
    for path, spec in registry.specs.items():
        if groups is not None and spec.group not in groups:
            continue
        new_value = get_by_path(params, path) - lr * get_by_path(directions, path)
        set_by_path(out, path, new_value)
    return out


def apply_hybrid_update(params: Any, directions: Any, registry: GeometryRegistry, lr: float) -> Any:
    out = apply_riemannian_updates(params, directions, registry, lr)
    out = apply_dual_updates(out, directions, registry, lr)
    out = apply_euclidean_updates(out, directions, registry, lr)
    return out


def apply_update_variant(params: Any, directions: Any, registry: GeometryRegistry, lr: float, variant: str) -> Any:
    if variant == "euclidean":
        return apply_selected_euclidean_updates(params, directions, registry, lr, None)
    if variant == "intrinsic":
        out = apply_riemannian_updates(params, directions, registry, lr)
        return apply_selected_euclidean_updates(out, directions, registry, lr, {"dual", "euc"})
    if variant == "dual":
        out = apply_dual_updates(params, directions, registry, lr)
        return apply_selected_euclidean_updates(out, directions, registry, lr, {"geom", "euc"})
    if variant == "hybrid":
        return apply_hybrid_update(params, directions, registry, lr)
    raise ValueError(f"Unsupported update variant '{variant}'")
