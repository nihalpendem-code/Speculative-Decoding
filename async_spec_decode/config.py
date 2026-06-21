"""
Central configuration for the async speculative decoding pipeline.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DraftConfig:
    model_name: str = "facebook/opt-125m"
    device: str = "cuda:0"
    dtype: str = "float16"
    # KV-cache size pre-allocated on the draft GPU (in tokens)
    max_kv_len: int = 2048


@dataclass
class TargetConfig:
    model_name: str = "facebook/opt-6.7b"
    device: str = "cuda:1"
    dtype: str = "float16"
    max_kv_len: int = 2048


@dataclass
class TreeConfig:
    # width × depth gives the tree shape.
    # width=4, depth=4 → up to 4+16+64+256 = 340 nodes (trim via max_tree_nodes)
    width: int = 4          # branching factor (top-K per node)
    depth: int = 4          # max speculative depth
    max_tree_nodes: int = 85  # hard cap on ring-buffer slot size
    temperature: float = 1.0
    top_p: float = 0.9


@dataclass
class BufferConfig:
    capacity: int = 16           # ring buffer slots
    max_context_len: int = 1024  # max prefix tokens stored per slot


@dataclass
class AsyncSDConfig:
    draft: DraftConfig = field(default_factory=DraftConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    tree: TreeConfig = field(default_factory=TreeConfig)
    buffer: BufferConfig = field(default_factory=BufferConfig)
    max_new_tokens: int = 256
    # How many tokens to generate as "warm-up" before we start measuring
    warmup_tokens: int = 16
