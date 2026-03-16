from __future__ import annotations

from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp

from ..blocks.normalized_attention import apply_normalized_attention
from ..blocks.normalized_linear import apply_normalized_linear
from ..blocks.normalized_mlp import apply_normalized_mlp
from ..blocks.orthomixer import apply_orthomixer
from ..blocks.router import router_weights
from ..configs.model import GeometryConfig, TransformerConfig
from ..geometry.registry import GeometryRegistry, LeafSpec


def _normalize_columns(matrix: jnp.ndarray) -> jnp.ndarray:
    return matrix / jnp.maximum(jnp.linalg.norm(matrix, axis=0, keepdims=True), 1e-8)


def _orthogonal_matrix(key: jax.Array, dim: int) -> jnp.ndarray:
    q, _ = jnp.linalg.qr(jax.random.normal(key, (dim, dim)))
    return q


def _output_dim(config: TransformerConfig) -> int:
    if config.task_name == "causal_lm":
        return config.vocab_size
    return config.num_classes


def init_transformer_params(key: jax.Array, config: TransformerConfig) -> Dict[str, Any]:
    keys = jax.random.split(key, 16)
    output_dim = _output_dim(config)
    params: Dict[str, Any] = {
        "embedding": {
            "token": {"table": 0.25 * jax.random.normal(keys[0], (config.vocab_size, config.embed_dim))},
            "position": {"table": 0.25 * jax.random.normal(keys[1], (config.seq_len, config.embed_dim))},
        },
        "attention": {
            "q_proj": {"weight": _normalize_columns(jax.random.normal(keys[2], (config.embed_dim, config.embed_dim))), "bias": jnp.zeros((config.embed_dim,))},
            "k_proj": {"weight": _normalize_columns(jax.random.normal(keys[3], (config.embed_dim, config.embed_dim))), "bias": jnp.zeros((config.embed_dim,))},
            "v_proj": {"weight": _normalize_columns(jax.random.normal(keys[4], (config.embed_dim, config.embed_dim))), "bias": jnp.zeros((config.embed_dim,))},
            "o_proj": {"weight": _normalize_columns(jax.random.normal(keys[5], (config.embed_dim, config.embed_dim))), "bias": jnp.zeros((config.embed_dim,))},
            "head_mixer": {"matrix": _orthogonal_matrix(keys[6], config.embed_dim)},
        },
        "mlp": {
            "experts": {
                f"expert_{idx}": {
                    "in_proj": {
                        "weight": _normalize_columns(jax.random.normal(keys[7 + 2 * idx], (config.embed_dim, config.mlp_dim))),
                        "bias": jnp.zeros((config.mlp_dim,)),
                    },
                    "out_proj": {
                        "weight": _normalize_columns(jax.random.normal(keys[8 + 2 * idx], (config.mlp_dim, config.embed_dim))),
                        "bias": jnp.zeros((config.embed_dim,)),
                    },
                }
                for idx in range(config.num_experts)
            }
        },
        "router": {"logits": jnp.zeros((config.num_experts,))},
        "mixer": {"matrix": _orthogonal_matrix(keys[11], config.embed_dim)},
        "classifier": {
            "weight": _normalize_columns(jax.random.normal(keys[12], (config.embed_dim, output_dim))),
            "bias": jnp.zeros((output_dim,)),
        },
    }
    return params


def build_transformer_registry(config: TransformerConfig, geometry: GeometryConfig | None = None) -> GeometryRegistry:
    geometry = geometry or GeometryConfig()
    specs = {
        ("embedding", "token", "table"): LeafSpec("euc", "euclidean"),
        ("embedding", "position", "table"): LeafSpec("euc", "euclidean"),
        ("router", "logits"): LeafSpec("dual", "simplex_dualflat"),
        ("mixer", "matrix"): LeafSpec("geom", geometry.mixer_geometry),
        ("classifier", "weight"): LeafSpec("geom", geometry.classifier_geometry),
        ("classifier", "bias"): LeafSpec("euc", "euclidean"),
    }
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        specs[("attention", proj, "weight")] = LeafSpec("geom", geometry.attention_geometry)
        specs[("attention", proj, "bias")] = LeafSpec("euc", "euclidean")
    specs[("attention", "head_mixer", "matrix")] = LeafSpec("geom", geometry.mixer_geometry)
    for idx in range(config.num_experts):
        base = ("mlp", "experts", f"expert_{idx}")
        specs[base + ("in_proj", "weight")] = LeafSpec("geom", geometry.mlp_geometry)
        specs[base + ("in_proj", "bias")] = LeafSpec("euc", "euclidean")
        specs[base + ("out_proj", "weight")] = LeafSpec("geom", geometry.mlp_geometry)
        specs[base + ("out_proj", "bias")] = LeafSpec("euc", "euclidean")
    return GeometryRegistry(specs)


def make_sequence_classification_batch(key: jax.Array, config: TransformerConfig, batch_size: int) -> Dict[str, jnp.ndarray]:
    if config.task_name == "edge_match":
        k_tokens, k_match, k_alt = jax.random.split(key, 3)
        x = jax.random.randint(k_tokens, (batch_size, config.seq_len), minval=0, maxval=config.vocab_size)
        labels = jax.random.bernoulli(k_match, 0.5, (batch_size,)).astype(jnp.int32)
        offsets = jax.random.randint(k_alt, (batch_size,), minval=1, maxval=config.vocab_size)
        last = jnp.where(labels == 1, x[:, 0], (x[:, 0] + offsets) % config.vocab_size)
        x = x.at[:, -1].set(last)
        return {"x": x, "y": labels}

    if config.task_name == "copy_prefix":
        if config.prefix_size <= 0 or config.prefix_size >= config.seq_len:
            raise ValueError("copy_prefix requires 0 < prefix_size < seq_len")
        k_tokens, k_match, k_alt = jax.random.split(key, 3)
        x = jax.random.randint(k_tokens, (batch_size, config.seq_len), minval=0, maxval=config.vocab_size)
        labels = jax.random.bernoulli(k_match, 0.5, (batch_size,)).astype(jnp.int32)
        prefix = x[:, : config.prefix_size]
        offsets = jax.random.randint(
            k_alt,
            (batch_size, config.prefix_size),
            minval=1,
            maxval=config.vocab_size,
        )
        shifted_prefix = (prefix + offsets) % config.vocab_size
        suffix = jnp.where(labels[:, None] == 1, prefix, shifted_prefix)
        x = x.at[:, -config.prefix_size :].set(suffix)
        return {"x": x, "y": labels}

    raise ValueError(f"Unsupported task_name '{config.task_name}'")


def transformer_forward(
    params: Dict[str, Any],
    tokens: jnp.ndarray,
    config: TransformerConfig | None = None,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    positions = jnp.arange(tokens.shape[1])
    x = params["embedding"]["token"]["table"][tokens] + params["embedding"]["position"]["table"][positions][None, :, :]
    attn_out, attn_aux = apply_normalized_attention(params["attention"], x)
    hidden = jnp.tanh(x + attn_out)
    route = router_weights(params["router"])
    mlp_out, mlp_aux = apply_normalized_mlp(params["mlp"], hidden, route)
    hidden = jnp.tanh(hidden + mlp_out)
    task_name = config.task_name if config is not None else "classification"
    if task_name == "causal_lm":
        mixed_hidden = apply_orthomixer(params["mixer"], hidden)
        logits = apply_normalized_linear(params["classifier"], mixed_hidden)
        mixed_norm = jnp.mean(jnp.linalg.norm(mixed_hidden, axis=-1))
    else:
        pooled = jnp.mean(hidden, axis=1)
        pooled = apply_orthomixer(params["mixer"], pooled)
        logits = apply_normalized_linear(params["classifier"], pooled)
        mixed_norm = jnp.mean(jnp.linalg.norm(pooled, axis=-1))

    token_norm = jnp.linalg.norm(hidden, axis=-1, keepdims=True)
    normalized = hidden / jnp.maximum(token_norm, 1e-8)
    cosine = jnp.einsum("bsd,btd->bst", normalized, normalized)
    collapse = jnp.mean(cosine)
    aux = {
        **attn_aux,
        **mlp_aux,
        "router_entropy": mlp_aux["router_entropy"],
        "collapse_cosine": collapse,
        "mixed_norm": mixed_norm,
    }
    return logits, aux
