"""Diagnostic probe contracts for Qwen4-35B-A3B QSA Indexer inspection."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IndexerProbeRecord:
    """Per-layer QSA Indexer diagnostic record captured during Phase 1 inference."""

    sample_id: str
    layer_idx: int
    selected_block_ids: tuple[int, ...]
    stale_block_ids: tuple[int, ...]
    active_block_ids: tuple[int, ...]
    stale_intrusion_rate: float
    active_recall_rate: float


__all__ = ["IndexerProbeRecord"]
