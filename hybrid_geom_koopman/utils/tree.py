from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

import jax
import jax.numpy as jnp

Path = Tuple[str, ...]


def tree_add(a: Any, b: Any) -> Any:
    return jax.tree_util.tree_map(lambda x, y: x + y, a, b)


def tree_sub(a: Any, b: Any) -> Any:
    return jax.tree_util.tree_map(lambda x, y: x - y, a, b)


def tree_mul(a: Any, scalar: float) -> Any:
    return jax.tree_util.tree_map(lambda x: scalar * x, a)


def tree_div(a: Any, scalar: float) -> Any:
    return jax.tree_util.tree_map(lambda x: x / scalar, a)


def tree_zeros_like(a: Any) -> Any:
    return jax.tree_util.tree_map(jnp.zeros_like, a)


def tree_l2_norm(a: Any) -> jnp.ndarray:
    leaves = jax.tree_util.tree_leaves(a)
    if not leaves:
        return jnp.array(0.0)
    return jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in leaves))


def tree_dot(a: Any, b: Any) -> jnp.ndarray:
    leaves_a = jax.tree_util.tree_leaves(a)
    leaves_b = jax.tree_util.tree_leaves(b)
    return sum(jnp.vdot(x, y).real for x, y in zip(leaves_a, leaves_b))


def tree_paths(tree: Any) -> List[Path]:
    out: List[Path] = []

    def _walk(node: Any, prefix: Path) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                _walk(v, prefix + (str(k),))
        else:
            out.append(prefix)

    _walk(tree, tuple())
    return out


def get_by_path(tree: Any, path: Path) -> Any:
    node = tree
    for p in path:
        node = node[p]
    return node


def set_by_path(tree: Dict[str, Any], path: Path, value: Any) -> Dict[str, Any]:
    if not path:
        raise ValueError("Cannot set empty path")
    node = tree
    for p in path[:-1]:
        node = node[p]
    node[path[-1]] = value
    return tree
