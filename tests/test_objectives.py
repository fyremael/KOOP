import jax.numpy as jnp

from hybrid_geom_koopman.objectives.potentials import orthogonality_interaction_potential, quadratic_potential


def test_quadratic_potential_is_normalized_by_parameter_count():
    small = {"leaf": jnp.ones((10,), dtype=jnp.float32)}
    large = {"leaf": jnp.ones((1000,), dtype=jnp.float32)}
    assert jnp.isclose(quadratic_potential(small, weight=1.0), quadratic_potential(large, weight=1.0))


def test_orthogonality_interaction_uses_smaller_side_for_wide_matrices():
    wide = {"leaf": jnp.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)}
    penalty = orthogonality_interaction_potential(wide, weight=1.0)
    assert jnp.isclose(penalty, 0.0)
