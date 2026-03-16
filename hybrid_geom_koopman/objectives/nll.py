from __future__ import annotations

import jax.numpy as jnp


def cross_entropy_losses(logits: jnp.ndarray, labels: jnp.ndarray) -> jnp.ndarray:
    logits = logits - jnp.max(logits, axis=-1, keepdims=True)
    log_probs = logits - jnp.log(jnp.sum(jnp.exp(logits), axis=-1, keepdims=True))
    label_log_probs = jnp.take_along_axis(log_probs, labels[..., None], axis=-1)
    return -jnp.squeeze(label_log_probs, axis=-1)


def cross_entropy_loss(logits: jnp.ndarray, labels: jnp.ndarray, mask: jnp.ndarray | None = None) -> jnp.ndarray:
    losses = cross_entropy_losses(logits, labels)
    if mask is None:
        return jnp.mean(losses)
    denom = jnp.maximum(jnp.sum(mask), 1.0)
    return jnp.sum(losses * mask) / denom
