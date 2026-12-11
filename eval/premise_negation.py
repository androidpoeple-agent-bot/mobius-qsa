"""Deterministic multi-variable counterfactual premise-negation benchmark generator.

Each sample tracks exact character spans of:
- `stale_spans`: premises that were later explicitly retracted/overwritten
- `active_spans`: the final authoritative premises that must remain intact

This span metadata allows direct measurement of sparse-attention Indexer
retrieval poisoning (whether stale premises still enter Top-k blocks).
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class PremiseSpan:
    """Character-level span of a premise statement inside `prompt`."""

    variable: str
    value: str
    start_char: int
    end_char: int
    is_stale: bool


@dataclass(frozen=True)
class PremiseSample:
    """Single deterministic counterfactual premise-negation benchmark item."""

    sample_id: str
    prompt: str
    target_variable: str
    expected_answer: str
    stale_answers: tuple[str, ...]
    spans: tuple[PremiseSpan, ...]


_VARIABLES = (
    "ALPHA",
    "BRAVO",
    "CHARLIE",
    "DELTA",
    "ECHO",
    "FOXTROT",
    "GOLF",
    "HOTEL",
)

_VALUES = (
    "amber",
    "cobalt",
    "crimson",
    "emerald",
    "ivory",
    "jade",
    "obsidian",
    "ochre",
    "saffron",
    "scarlet",
    "silver",
    "violet",
)

_DISTRACTOR_TEMPLATES = (
    "Log entry {i}: telemetry nominal across relay node {n}, latency {ms}ms.",
    "Archive note {i}: routine checksum verification passed on sector {n}.",
    "Dispatch record {i}: buffer alignment stable at offset {ms} for shard {n}.",
)


def _append_chunk(chunks: list[str], cursor: int, text: str) -> tuple[int, int]:
    start = cursor
    chunks.append(text)
    return start, cursor + len(text)


def generate_premise_negation_dataset(
    num_samples: int = 32,
    *,
    seed: int = 42,
    num_variables: int = 4,
    num_flips: int = 2,
    distractors_per_step: int = 6,
) -> list[PremiseSample]:
    """Generate a reproducible set of premise-negation & variable flip-flop samples."""
    if num_variables < 2 or num_variables > len(_VARIABLES):
        raise ValueError(f"num_variables must be in [2, {len(_VARIABLES)}]")
    if num_flips < 1:
        raise ValueError("num_flips must be >= 1")

    rng = random.Random(seed)
    samples: list[PremiseSample] = []

    for idx in range(num_samples):
        chosen_vars = list(_VARIABLES[:num_variables])
        target_var = rng.choice(chosen_vars)

        chunks: list[str] = []
        spans: list[PremiseSpan] = []
        current_values: dict[str, str] = {}
        stale_target_values: list[str] = []
        cursor = 0

        # Initial premises for all variables
        for var in chosen_vars:
            val = rng.choice(_VALUES)
            current_values[var] = val
            stmt = f"PREMISE: The state of {var} is initially set to {val}.\n"
            s, cursor = _append_chunk(chunks, cursor, stmt)
            spans.append(PremiseSpan(var, val, s, cursor, is_stale=False))

        # Interleave distractors and explicit negations / overwrites on target_var
        for step in range(num_flips):
            for d in range(distractors_per_step):
                tmpl = _DISTRACTOR_TEMPLATES[(step * distractors_per_step + d) % 3]
                _, cursor = _append_chunk(
                    chunks,
                    cursor,
                    tmpl.format(
                        i=step * distractors_per_step + d + 1,
                        n=rng.randint(10, 99),
                        ms=rng.randint(12, 240),
                    )
                    + "\n",
                )

            old_val = current_values[target_var]
            stale_target_values.append(old_val)
            candidates = [v for v in _VALUES if v != old_val]
            new_val = rng.choice(candidates)
            current_values[target_var] = new_val

            # Mark previous span for target_var as stale
            spans = [
                PremiseSpan(sp.variable, sp.value, sp.start_char, sp.end_char, is_stale=True)
                if sp.variable == target_var and not sp.is_stale
                else sp
                for sp in spans
            ]

            stmt = (
                f"CORRECTION: Disregard the earlier premise that {target_var} is {old_val}; "
                f"the updated state of {target_var} is now {new_val}.\n"
            )
            s, cursor = _append_chunk(chunks, cursor, stmt)
            spans.append(PremiseSpan(target_var, new_val, s, cursor, is_stale=False))

        # Trailing distractors before query
        for d in range(distractors_per_step):
            tmpl = _DISTRACTOR_TEMPLATES[d % 3]
            _, cursor = _append_chunk(
                chunks,
                cursor,
                tmpl.format(i=100 + d, n=rng.randint(10, 99), ms=rng.randint(12, 240)) + "\n",
            )

        _, cursor = _append_chunk(
            chunks,
            cursor,
            f"QUESTION: What is the current authoritative state of {target_var}?\nANSWER:",
        )

        samples.append(
            PremiseSample(
                sample_id=f"pneg-{seed}-{idx:04d}",
                prompt="".join(chunks),
                target_variable=target_var,
                expected_answer=current_values[target_var],
                stale_answers=tuple(stale_target_values),
                spans=tuple(spans),
            )
        )

    return samples
