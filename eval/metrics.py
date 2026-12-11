"""Evaluation metrics for premise erasure and sparse-attention Indexer poisoning."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalSummary:
    """Aggregate benchmark results for a single evaluation run."""

    total: int
    exact_match_rate: float
    stale_poison_rate: float
    other_error_rate: float


def compute_eval_summary(
    predictions: list[str],
    expected: list[str],
    stale_sets: list[tuple[str, ...]],
) -> EvalSummary:
    """Compute exact match vs. stale-premise poisoning rate."""
    if not (len(predictions) == len(expected) == len(stale_sets)):
        raise ValueError("predictions, expected, and stale_sets must have identical length")
    total = len(predictions)
    if total == 0:
        raise ValueError("cannot compute metrics on empty predictions")

    exact = 0
    poisoned = 0
    other = 0

    for pred, exp, stales in zip(predictions, expected, stale_sets, strict=True):
        norm_pred = pred.strip().lower()
        norm_exp = exp.strip().lower()
        norm_stales = {s.strip().lower() for s in stales if s.strip().lower() != norm_exp}

        if norm_exp in norm_pred and not any(s in norm_pred for s in norm_stales):
            exact += 1
        elif any(s in norm_pred for s in norm_stales):
            poisoned += 1
        else:
            other += 1

    return EvalSummary(
        total=total,
        exact_match_rate=exact / total,
        stale_poison_rate=poisoned / total,
        other_error_rate=other / total,
    )


def compute_indexer_poison_rate(
    selected_block_ids: list[int],
    stale_block_ids: set[int],
) -> float:
    """Fraction of stale premise blocks that still intrude into Top-k Indexer selections."""
    if not stale_block_ids:
        return 0.0
    selected = set(selected_block_ids)
    intruded = selected & stale_block_ids
    return len(intruded) / len(stale_block_ids)
