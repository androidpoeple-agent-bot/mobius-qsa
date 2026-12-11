"""Zero-dependency mathematical reference operators for Mobius-QSA physics verification.

Provides exact scalar/vector reference formulas for:
- Plan A (`mobius_qsa`): Slotted cumulative contextual phase modulation
  (pi * sigmoid(z) initialized at bias=-4.0, applied on polarity subspace).
- Plan B (`forgetting_indexer`): O(1) cumulative scalar log-forgetting bias
  for monotonic suppression of retracted blocks inside QSA Indexer.
- Control (`global_flip`): Rank-1 global query sign flip (Su Jianlin critique).

These reference operators run in pure Python on CPU CI without PyTorch and serve
as the exact numerical oracle for GPU kernel parity tests.
"""

from __future__ import annotations

import math


def sigmoid(x: float) -> float:
    """Numerically stable scalar sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def slotted_cumulative_phase(
    gate_logits: list[float],
    slot_weights: list[list[float]],
) -> list[list[float]]:
    """Compute cumulative slotted phase Phi[t][s] = sum_{tau <= t} pi * sigmoid(z_tau) * w_tau[s].

    When a retraction token activates slot s with z_tau >> 0, Phi shifts by ~pi
    on slot s alone, leaving orthogonal topic slots unperturbed.
    """
    if len(gate_logits) != len(slot_weights):
        raise ValueError("gate_logits and slot_weights must have identical sequence length")
    if not gate_logits:
        return []
    num_slots = len(slot_weights[0])
    cum = [0.0] * num_slots
    out: list[list[float]] = []
    for z, w in zip(gate_logits, slot_weights, strict=True):
        if len(w) != num_slots:
            raise ValueError("inconsistent slot_weights dimension")
        delta = math.pi * sigmoid(z)
        cum = [c + delta * ws for c, ws in zip(cum, w, strict=True)]
        out.append(list(cum))
    return out


def slotted_polarity_cosine(
    phi_query: list[float],
    phi_key: list[float],
    slot_mask: list[float],
) -> float:
    """Effective polarity factor sum_s slot_mask[s] * cos(phi_query[s] - phi_key[s])."""
    if not (len(phi_query) == len(phi_key) == len(slot_mask)):
        raise ValueError("phi_query, phi_key, and slot_mask must share the same slot count")
    total_w = sum(slot_mask)
    if total_w <= 0.0:
        raise ValueError("slot_mask must have positive sum")
    return (
        sum(w * math.cos(pq - pk) for pq, pk, w in zip(phi_query, phi_key, slot_mask, strict=True))
        / total_w
    )


def cumulative_forgetting_bias(
    alpha_logits: list[float],
    *,
    eps: float = 1e-6,
) -> list[float]:
    """Compute Plan B O(1) cumulative forgetting potential F[t] = sum_{tau <= t} log(1 - alpha_tau).

    The relative forgetting penalty from key j to query i (i >= j) is F[i] - F[j] <= 0,
    which is strictly non-positive and monotonically suppresses stale keys as
    forgetting gates fire between j and i.
    """
    cum = 0.0
    out: list[float] = []
    for z in alpha_logits:
        alpha = sigmoid(z)
        step = math.log(max(eps, 1.0 - alpha))
        cum += step
        out.append(cum)
    return out


def relative_forgetting_penalty(cum_f: list[float], query_pos: int, key_pos: int) -> float:
    """Return F[query_pos] - F[key_pos] <= 0 for causal pair query_pos >= key_pos."""
    if query_pos < key_pos:
        raise ValueError("causal constraint violated: query_pos must be >= key_pos")
    return cum_f[query_pos] - cum_f[key_pos]
