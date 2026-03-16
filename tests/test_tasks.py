import jax
import jax.numpy as jnp

from hybrid_geom_koopman.configs.model import TransformerConfig
from hybrid_geom_koopman.models.transformer import make_sequence_classification_batch


def test_copy_prefix_task_respects_labels():
    config = TransformerConfig(seq_len=10, prefix_size=3, task_name="copy_prefix")
    batch = make_sequence_classification_batch(jax.random.PRNGKey(0), config, batch_size=32)
    prefix = batch["x"][:, :3]
    suffix = batch["x"][:, -3:]
    matches = jnp.all(prefix == suffix, axis=-1).astype(jnp.int32)
    assert jnp.array_equal(matches, batch["y"])
