from __future__ import annotations

from typing import Any

from .base import MetricOperator
from ..utils.tree import tree_add, tree_mul


class HybridMetric(MetricOperator):
    def __init__(self, fisher_provider: MetricOperator, intrinsic_provider: MetricOperator, beta: float = 1.0):
        self.fisher_provider = fisher_provider
        self.intrinsic_provider = intrinsic_provider
        self.beta = beta

    def apply(self, params: Any, tangent: Any) -> Any:
        return tree_add(
            self.fisher_provider.apply(params, tangent),
            tree_mul(self.intrinsic_provider.apply(params, tangent), self.beta),
        )

    def solve(self, params: Any, cotangent: Any) -> Any:
        fisher = self.fisher_provider.solve(params, cotangent)
        intrinsic = self.intrinsic_provider.solve(params, cotangent)
        return tree_add(fisher, tree_mul(intrinsic, self.beta))
