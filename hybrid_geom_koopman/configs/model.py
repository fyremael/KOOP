from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int = 8
    seq_len: int = 6
    embed_dim: int = 8
    mlp_dim: int = 12
    num_classes: int = 2
    num_experts: int = 2
    task_name: str = "edge_match"
    prefix_size: int = 1


@dataclass(frozen=True)
class GeometryConfig:
    attention_geometry: str = "oblique"
    mixer_geometry: str = "orthogonal"
    classifier_geometry: str = "oblique"
    mlp_geometry: str = "oblique"
