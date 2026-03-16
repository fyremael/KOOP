import jax
import jax.numpy as jnp

from hybrid_geom_koopman.configs.diagnostics import DiagnosticsConfig
from hybrid_geom_koopman.configs.model import TransformerConfig
from hybrid_geom_koopman.geometry.registry import GeometryRegistry, LeafSpec
from hybrid_geom_koopman.models.transformer import init_transformer_params, transformer_forward
from hybrid_geom_koopman.objectives.composed import ObjectiveConfig
from hybrid_geom_koopman.objectives.nll import cross_entropy_losses
from hybrid_geom_koopman.train.eval import evaluate_batch


def test_causal_lm_eval_reports_token_and_byte_metrics():
    config = TransformerConfig(task_name="causal_lm", vocab_size=257, seq_len=8, num_classes=257)
    params = init_transformer_params(jax.random.PRNGKey(0), config)
    registry = GeometryRegistry({
        ("embedding", "token", "table"): LeafSpec("euc", "euclidean"),
        ("embedding", "position", "table"): LeafSpec("euc", "euclidean"),
        ("router", "logits"): LeafSpec("dual", "simplex_dualflat"),
        ("mixer", "matrix"): LeafSpec("geom", "orthogonal"),
        ("classifier", "weight"): LeafSpec("geom", "oblique"),
        ("classifier", "bias"): LeafSpec("euc", "euclidean"),
        ("attention", "q_proj", "weight"): LeafSpec("geom", "oblique"),
        ("attention", "q_proj", "bias"): LeafSpec("euc", "euclidean"),
        ("attention", "k_proj", "weight"): LeafSpec("geom", "oblique"),
        ("attention", "k_proj", "bias"): LeafSpec("euc", "euclidean"),
        ("attention", "v_proj", "weight"): LeafSpec("geom", "oblique"),
        ("attention", "v_proj", "bias"): LeafSpec("euc", "euclidean"),
        ("attention", "o_proj", "weight"): LeafSpec("geom", "oblique"),
        ("attention", "o_proj", "bias"): LeafSpec("euc", "euclidean"),
        ("attention", "head_mixer", "matrix"): LeafSpec("geom", "orthogonal"),
        ("mlp", "experts", "expert_0", "in_proj", "weight"): LeafSpec("geom", "oblique"),
        ("mlp", "experts", "expert_0", "in_proj", "bias"): LeafSpec("euc", "euclidean"),
        ("mlp", "experts", "expert_0", "out_proj", "weight"): LeafSpec("geom", "oblique"),
        ("mlp", "experts", "expert_0", "out_proj", "bias"): LeafSpec("euc", "euclidean"),
        ("mlp", "experts", "expert_1", "in_proj", "weight"): LeafSpec("geom", "oblique"),
        ("mlp", "experts", "expert_1", "in_proj", "bias"): LeafSpec("euc", "euclidean"),
        ("mlp", "experts", "expert_1", "out_proj", "weight"): LeafSpec("geom", "oblique"),
        ("mlp", "experts", "expert_1", "out_proj", "bias"): LeafSpec("euc", "euclidean"),
    })
    batch = {
        "x": jnp.arange(16, dtype=jnp.int32).reshape(2, 8) % 257,
        "y": (jnp.arange(16, dtype=jnp.int32).reshape(2, 8) + 1) % 257,
        "mask": jnp.ones((2, 8), dtype=jnp.float32),
        "target_byte_count": jnp.ones((2, 8), dtype=jnp.float32),
    }
    payload = evaluate_batch(
        lambda params, x: transformer_forward(params, x, config=config),
        params,
        batch,
        registry,
        ObjectiveConfig(),
        diagnostics_config=DiagnosticsConfig(),
    )
    assert "bits_per_token" in payload["eval_metrics"]
    assert payload["eval_metrics"]["bits_per_token"] > 0.0
    assert "bits_per_byte" in payload["eval_metrics"]
    assert payload["eval_metrics"]["bits_per_byte"] > 0.0


def test_cross_entropy_losses_handles_large_vocab_without_one_hot():
    logits = jnp.zeros((2, 50000), dtype=jnp.float32)
    labels = jnp.array([0, 49999], dtype=jnp.int32)
    losses = cross_entropy_losses(logits, labels)
    assert losses.shape == (2,)
    assert jnp.all(losses > 0.0)
