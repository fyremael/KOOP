import jax.numpy as jnp

from hybrid_geom_koopman.geometry.dualflat import SimplexDualFlat


def test_coordinate_transforms_are_consistent():
    dual = SimplexDualFlat()
    xi = jnp.array([0.2, -0.4, 0.1])
    eta = dual.natural_to_expectation(xi)
    xi_roundtrip = dual.expectation_to_natural(eta)
    assert jnp.allclose(dual.natural_to_expectation(xi_roundtrip), eta, atol=1e-6)


def test_mirror_step_stays_on_simplex():
    dual = SimplexDualFlat()
    xi = jnp.array([0.1, -0.2, 0.0])
    grad = jnp.array([0.3, -0.1, 0.2])
    xi_new = dual.mirror_step(xi, grad, 0.5)
    probs = dual.natural_to_expectation(xi_new)
    assert jnp.all(probs > 0)
    assert jnp.allclose(jnp.sum(probs), 1.0)
