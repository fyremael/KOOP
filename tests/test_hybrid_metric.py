import jax
import jax.numpy as jnp

from hybrid_geom_koopman.geometry.registry import GeometryRegistry, LeafSpec
from hybrid_geom_koopman.metrics.fisher import DiagonalFisherMetric, DiagonalFisherState
from hybrid_geom_koopman.metrics.hybrid import HybridMetric
from hybrid_geom_koopman.metrics.intrinsic import IntrinsicMetric


def test_hybrid_metric_solve_matches_shapes():
    params = {"w": jnp.array([1.0, 0.0, 0.0]), "b": jnp.array([0.0])}
    grads = {"w": jnp.array([0.5, 0.5, 0.0]), "b": jnp.array([0.2])}
    registry = GeometryRegistry({("w",): LeafSpec("geom", "sphere"), ("b",): LeafSpec("euc", "euclidean")})
    fisher = DiagonalFisherMetric(DiagonalFisherState(diag=jax.tree_util.tree_map(lambda x: jnp.ones_like(x), params)))
    intrinsic = IntrinsicMetric(registry)
    hybrid = HybridMetric(fisher, intrinsic, beta=0.5)
    out = hybrid.solve(params, grads)
    assert out["w"].shape == params["w"].shape
    assert out["b"].shape == params["b"].shape
