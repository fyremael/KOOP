from __future__ import annotations

from typing import Protocol, Any


class MetricOperator(Protocol):
    def apply(self, params: Any, tangent: Any) -> Any: ...
    def solve(self, params: Any, cotangent: Any) -> Any: ...
