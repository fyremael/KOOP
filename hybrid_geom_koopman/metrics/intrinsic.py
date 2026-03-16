from __future__ import annotations

from copy import deepcopy
from typing import Any

import jax

from .base import MetricOperator
from ..geometry.registry import GeometryRegistry
from ..utils.tree import get_by_path, set_by_path


class IntrinsicMetric(MetricOperator):
    def __init__(self, registry: GeometryRegistry):
        self.registry = registry

    def apply(self, params: Any, tangent: Any) -> Any:
        out = deepcopy(tangent)
        for path in self.registry.specs:
            geom = self.registry.geometry_for(path)
            spec = self.registry.spec_for(path)
            if spec.group == "geom":
                value = geom.intrinsic_apply(get_by_path(params, path), get_by_path(tangent, path))
                set_by_path(out, path, value)
        return out

    def solve(self, params: Any, cotangent: Any) -> Any:
        out = deepcopy(cotangent)
        for path in self.registry.specs:
            geom = self.registry.geometry_for(path)
            spec = self.registry.spec_for(path)
            if spec.group == "geom":
                value = geom.intrinsic_solve(get_by_path(params, path), get_by_path(cotangent, path))
                set_by_path(out, path, value)
        return out
