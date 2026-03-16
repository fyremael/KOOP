import jax
import jax.numpy as jnp
from pathlib import Path

from hybrid_geom_koopman.geometry.registry import GeometryRegistry, LeafSpec
from hybrid_geom_koopman.koopman.observables import OBSERVABLE_NAMES
from hybrid_geom_koopman.models.toy import ToyModelConfig, init_toy_params, toy_forward
from hybrid_geom_koopman.objectives.composed import ObjectiveConfig, total_objective
from hybrid_geom_koopman.configs.optimizer import OptimizerConfig
from hybrid_geom_koopman.train.state import TrainState
from hybrid_geom_koopman.train.step import _hybrid_entropy_scale, build_train_step


def make_state(buffer_rows: int = 0, lr: float = 5e-2):
    key = jax.random.PRNGKey(0)
    params = init_toy_params(key, ToyModelConfig())
    registry = GeometryRegistry({
        ("branch1", "weight"): LeafSpec("geom", "oblique"),
        ("branch1", "bias"): LeafSpec("euc", "euclidean"),
        ("branch2", "weight"): LeafSpec("geom", "oblique"),
        ("branch2", "bias"): LeafSpec("euc", "euclidean"),
        ("router", "logits"): LeafSpec("dual", "simplex_dualflat"),
        ("mixer", "matrix"): LeafSpec("geom", "orthogonal"),
        ("classifier", "weight"): LeafSpec("geom", "oblique"),
        ("classifier", "bias"): LeafSpec("euc", "euclidean"),
    })
    fisher_diag = jax.tree_util.tree_map(lambda x: jnp.ones_like(x) * 1e-3, params)
    koopman_buffer = jnp.zeros((buffer_rows, len(OBSERVABLE_NAMES)), dtype=jnp.float32)
    return TrainState(params=params, fisher_diag=fisher_diag, registry=registry, lr=lr, koopman_buffer=koopman_buffer)


def test_single_step_is_finite_and_constraints_hold():
    state = make_state()
    step_fn = build_train_step(toy_forward, ObjectiveConfig(), beta=0.1)
    batch = {
        "x": jnp.array([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]]),
        "y": jnp.array([0, 1]),
    }
    new_state = step_fn(state, batch)
    assert jnp.isfinite(new_state.metrics["loss"])
    assert float(jnp.max(jnp.abs(new_state.params["mixer"]["matrix"].T @ new_state.params["mixer"]["matrix"] - jnp.eye(4)))) < 1e-5


def test_jitted_step_updates_observable_buffer():
    state = make_state(buffer_rows=4)
    step_fn = jax.jit(build_train_step(toy_forward, ObjectiveConfig(), beta=0.1))
    batch = {
        "x": jnp.array([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]]),
        "y": jnp.array([0, 1]),
    }
    new_state = step_fn(state, batch)
    assert new_state.koopman_buffer.shape == (4, len(OBSERVABLE_NAMES))
    assert int(new_state.koopman_count) == 1
    assert jnp.all(jnp.isfinite(new_state.koopman_buffer[0]))


def test_small_step_reduces_toy_objective():
    state = make_state(lr=1e-3)
    batch = {
        "x": jnp.array([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]]),
        "y": jnp.array([0, 1]),
    }
    objective = ObjectiveConfig()
    step_fn = build_train_step(
        toy_forward,
        objective,
        optimizer_config=OptimizerConfig(variant="euclidean", lr=1e-3),
    )
    logits_before, aux_before = toy_forward(state.params, batch["x"])
    loss_before, _ = total_objective(logits_before, batch["y"], state.params, state.registry, objective, model_aux=aux_before)
    new_state = step_fn(state, batch)
    logits_after, aux_after = toy_forward(new_state.params, batch["x"])
    loss_after, _ = total_objective(logits_after, batch["y"], new_state.params, new_state.registry, objective, model_aux=aux_after)
    assert loss_after <= loss_before + 1e-5


def test_hybrid_entropy_scale_warmup_reaches_target_weight():
    config = OptimizerConfig(hybrid_entropy_weight=0.2, hybrid_entropy_schedule="linear_warmup", hybrid_entropy_warmup_steps=10)
    assert jnp.isclose(_hybrid_entropy_scale(jnp.array(0), config), 0.02)
    assert jnp.isclose(_hybrid_entropy_scale(jnp.array(9), config), 0.2)
    assert jnp.isclose(_hybrid_entropy_scale(jnp.array(20), config), 0.2)
