"""Configuration and pluggable attention-variant registry aligned with Qwen4 3:1 topology."""

from __future__ import annotations

from dataclasses import dataclass

ATTENTION_VARIANTS: dict[str, str] = {
    "baseline": "Standard 3:1 Gated DeltaNet + QSA/DSA without premise-erasure modulation",
    "global_flip": "Rank-1 query phase flip control (Su Jianlin global-flip critique)",
    "mobius_qsa": "Slotted cumulative contextual phase modulation on QSA & Indexer (Plan A)",
    "forgetting_indexer": "O(1) cumulative scalar suppression bias on QSA Indexer (Plan B)",
}


@dataclass(frozen=True)
class HybridConfig:
    """1:1 scaled-down Qwen4-style hybrid architecture configuration."""

    variant: str = "baseline"
    num_blocks: int = 2
    linear_layers_per_block: int = 3
    sparse_layers_per_block: int = 1
    d_model: int = 512
    num_heads: int = 8
    num_kv_heads: int = 2
    head_dim: int = 64
    qsa_block_size: int = 4
    qsa_topk_blocks: int = 64
    qk_norm: bool = True
    num_topic_slots: int = 8
    gate_init_bias: float = -4.0

    @property
    def total_layers(self) -> int:
        return self.num_blocks * (self.linear_layers_per_block + self.sparse_layers_per_block)

    def __post_init__(self) -> None:
        validate_variant(self.variant)
        if self.d_model != self.num_heads * self.head_dim:
            raise ValueError("d_model must equal num_heads * head_dim")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for rotary phase modulation")


def validate_variant(variant: str) -> str:
    """Validate that a requested experimental variant is registered."""
    if variant not in ATTENTION_VARIANTS:
        valid = ", ".join(sorted(ATTENTION_VARIANTS))
        raise ValueError(f"Unknown attention variant '{variant}'. Expected one of: {valid}")
    return variant
