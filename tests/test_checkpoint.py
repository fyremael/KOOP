from pathlib import Path
from uuid import uuid4

import jax
import jax.numpy as jnp

from hybrid_geom_koopman.geometry.registry import GeometryRegistry, LeafSpec
from hybrid_geom_koopman.train.checkpoint import load_checkpoint, save_checkpoint
from hybrid_geom_koopman.train.state import TrainState


def test_checkpoint_roundtrip_preserves_step_and_params():
    params = {"w": jnp.array([1.0, 2.0])}
    registry = GeometryRegistry({("w",): LeafSpec("euc", "euclidean")})
    state = TrainState(
        params=params,
        fisher_diag={"w": jnp.ones((2,))},
        registry=registry,
        lr=1e-2,
        rng=jax.random.PRNGKey(0),
        step=jnp.array(7, dtype=jnp.int32),
    )
    path = Path("test_artifacts") / f"checkpoint_{uuid4().hex}.pkl"
    save_checkpoint(path, state, metadata={"consumed_train_batches": 7})
    restored, metadata = load_checkpoint(path)
    assert int(restored.step) == 7
    assert jnp.allclose(restored.params["w"], state.params["w"])
    assert metadata["consumed_train_batches"] == 7
