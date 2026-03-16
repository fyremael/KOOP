from __future__ import annotations

from dataclasses import dataclass
import pickle
from pathlib import Path
from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np

from ..geometry.registry import GeometryRegistry, LeafSpec
from .state import TrainState


def _tree_to_numpy(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda x: np.asarray(x), tree)


def _tree_to_jax(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x), tree)


def serialize_train_state(state: TrainState) -> Dict[str, Any]:
    specs = [(path, spec.group, spec.geometry) for path, spec in state.registry.specs.items()]
    return {
        "params": _tree_to_numpy(state.params),
        "fisher_diag": _tree_to_numpy(state.fisher_diag),
        "rng": np.asarray(state.rng),
        "step": int(state.step),
        "metrics": _tree_to_numpy(state.metrics),
        "metric_stats": _tree_to_numpy(state.metric_stats),
        "koopman_buffer": np.asarray(state.koopman_buffer),
        "koopman_count": int(state.koopman_count),
        "optimizer_aux": _tree_to_numpy(state.optimizer_aux),
        "registry_specs": specs,
        "lr": state.lr,
    }


def deserialize_train_state(payload: Dict[str, Any]) -> TrainState:
    registry = GeometryRegistry({
        tuple(path): LeafSpec(group, geometry)
        for path, group, geometry in payload["registry_specs"]
    })
    return TrainState(
        params=_tree_to_jax(payload["params"]),
        fisher_diag=_tree_to_jax(payload["fisher_diag"]),
        registry=registry,
        lr=float(payload["lr"]),
        rng=jnp.asarray(payload["rng"]),
        step=jnp.array(payload["step"], dtype=jnp.int32),
        metrics=_tree_to_jax(payload["metrics"]),
        metric_stats=_tree_to_jax(payload["metric_stats"]),
        koopman_buffer=jnp.asarray(payload["koopman_buffer"]),
        koopman_count=jnp.array(payload["koopman_count"], dtype=jnp.int32),
        optimizer_aux=_tree_to_jax(payload["optimizer_aux"]),
    )


def save_checkpoint(path: str | Path, state: TrainState, metadata: Dict[str, Any] | None = None) -> Path:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state": serialize_train_state(state),
        "metadata": metadata or {},
    }
    with checkpoint_path.open("wb") as handle:
        pickle.dump(payload, handle)
    return checkpoint_path


def load_checkpoint(path: str | Path) -> tuple[TrainState, Dict[str, Any]]:
    checkpoint_path = Path(path)
    with checkpoint_path.open("rb") as handle:
        payload = pickle.load(handle)
    return deserialize_train_state(payload["state"]), payload.get("metadata", {})
