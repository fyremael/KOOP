from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple

from .base import EuclideanGeometry
from .dualflat import SimplexDualFlat
from .oblique import ObliqueGeometry
from .orthogonal import OrthogonalGeometry
from .sphere import SphereGeometry
from .stiefel import StiefelGeometry
from ..utils.tree import Path, tree_paths


@dataclass(frozen=True)
class LeafSpec:
    group: str
    geometry: str


_GEOMETRIES = {
    "euclidean": EuclideanGeometry(),
    "sphere": SphereGeometry(),
    "oblique": ObliqueGeometry(),
    "stiefel": StiefelGeometry(),
    "orthogonal": OrthogonalGeometry(),
}

_DUALS = {
    "simplex_dualflat": SimplexDualFlat(),
}


class GeometryRegistry:
    def __init__(self, specs: Mapping[Path, LeafSpec]):
        self.specs = dict(specs)

    def spec_for(self, path: Path) -> LeafSpec:
        if path not in self.specs:
            raise KeyError(f"Missing geometry spec for path {path}")
        return self.specs[path]

    def geometry_for(self, path: Path):
        spec = self.spec_for(path)
        if spec.group == "dual":
            return _DUALS[spec.geometry]
        return _GEOMETRIES[spec.geometry]

    def validate_tree(self, tree: Any) -> None:
        paths = set(tree_paths(tree))
        missing = paths.difference(self.specs)
        extra = set(self.specs).difference(paths)
        if missing:
            raise ValueError(f"Missing specs for paths: {sorted(missing)}")
        if extra:
            raise ValueError(f"Specs refer to nonexistent paths: {sorted(extra)}")
