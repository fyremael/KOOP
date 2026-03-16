import jax.numpy as jnp

from hybrid_geom_koopman.geometry.sphere import SphereGeometry
from hybrid_geom_koopman.geometry.stiefel import StiefelGeometry


def test_sphere_projection_is_tangent():
    geom = SphereGeometry()
    x = jnp.array([1.0, 0.0, 0.0])
    g = jnp.array([1.0, 2.0, 3.0])
    p = geom.project_tangent(x, g)
    assert jnp.allclose(jnp.vdot(x, p), 0.0)


def test_stiefel_qr_retraction_preserves_orthogonality():
    geom = StiefelGeometry(retraction="qr")
    w = jnp.eye(3)
    step = 0.1 * jnp.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    w_new = geom.retract(w, step)
    assert jnp.allclose(w_new.T @ w_new, jnp.eye(3), atol=1e-5)
