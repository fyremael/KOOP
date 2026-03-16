import jax.numpy as jnp

from hybrid_geom_koopman.koopman.edmd import fit_edmd


def test_edmd_recovers_scalar_linear_map():
    lam = 0.8
    obs = jnp.array([[1.0], [0.8], [0.64], [0.512], [0.4096]])
    result = fit_edmd(obs)
    assert jnp.allclose(result.operator[0, 0], lam, atol=1e-3)


def test_affine_lift_expands_feature_dimension():
    obs = jnp.array([[1.0, 0.5], [0.8, 0.4], [0.64, 0.32]])
    result = fit_edmd(obs, lift="affine")
    assert result.lifted_x.shape[1] == obs.shape[1] + 1
