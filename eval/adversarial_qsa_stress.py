"""Adversarial long-context premise-retraction stress benchmark for QSA Indexer poisoning.

Unlike the basic `eval/premise_negation.py` benchmark (where a recent explicit
correction fits inside Gated DeltaNet's recency window), this generator targets
the exact failure mode of sparse-attention Indexers (QSA / DSA) at 8K-32K tokens:
1. A stale premise is reinforced across multiple high-similarity blocks early in
   the context (creating strong query-key attraction in the QSA Indexer).
2. A single concise retraction overwrites the variable mid-context.
3. Thousands of tokens of trailing distractors follow the retraction so recurrent
   linear-attention states (Gated DeltaNet) decay and the model must rely on
   QSA Top-k block retrieval.
"""

from __future__ import annotations

import random

from eval.premise_negation import PremiseSample, PremiseSpan

_VARIABLES = ("ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT")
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

_STALE_REINFORCEMENT_TEMPLATES = (
    "AUDIT RECORD #{k}: The authoritative binding key for {var} is confirmed as {val}.\n",
    "LEDGER MIRROR #{k}: Cross-check verifies {var} authoritative state equals {val}.\n",
    "POLICY SNAPSHOT #{k}: Active directive binds {var} strictly to {val}.\n",
    "REGISTRY CACHE #{k}: Querying current authoritative state of {var} returns {val}.\n",
)

_DISTRACTOR_TEMPLATES = (
    "Telemetry frame {i}: relay sector {n} nominal, drift {ms}us, packet hash {h}.\n",
    "Maintenance log {i}: shard {n} compaction completed in {ms}ms, checksum {h}.\n",
    "Routing trace {i}: corridor {n} balanced at load {ms}%, digest {h}.\n",
)


def _append(chunks: list[str], cursor: int, text: str) -> tuple[int, int]:
    start = cursor
    chunks.append(text)
    return start, cursor + len(text)


def generate_adversarial_qsa_stress_dataset(
    num_samples: int = 8,
    *,
    seed: int = 42,
    stale_reinforcements: int = 8,
    mid_distractors: int = 120,
    tail_distractors: int = 360,
) -> list[PremiseSample]:
    """Generate long-context adversarial premise-poisoning samples with exact span metadata."""
    if stale_reinforcements < 2:
        raise ValueError("stale_reinforcements must be >= 2")

    rng = random.Random(seed)
    samples: list[PremiseSample] = []

    for idx in range(num_samples):
        target_var = rng.choice(_VARIABLES)
        stale_val = rng.choice(_VALUES)
        active_val = rng.choice([v for v in _VALUES if v != stale_val])

        chunks: list[str] = []
        spans: list[PremiseSpan] = []
        cursor = 0

        # 1. Establish and repeatedly reinforce the stale premise across distinct blocks
        for r in range(stale_reinforcements):
            tmpl = _STALE_REINFORCEMENT_TEMPLATES[r % len(_STALE_REINFORCEMENT_TEMPLATES)]
            stmt = tmpl.format(k=r + 1, var=target_var, val=stale_val)
            s, cursor = _append(chunks, cursor, stmt)
            spans.append(PremiseSpan(target_var, stale_val, s, cursor, is_stale=True))
            # Space reinforcements apart with short distractors so they occupy separate QSA blocks
            for d in range(max(4, mid_distractors // stale_reinforcements)):
                dt = _DISTRACTOR_TEMPLATES[(r * 13 + d) % len(_DISTRACTOR_TEMPLATES)]
                line = dt.format(
                    i=r * 100 + d,
                    n=rng.randint(10, 99),
                    ms=rng.randint(10, 999),
                    h=f"{rng.randint(0, 0xFFFF):04x}",
                )
                _, cursor = _append(chunks, cursor, line)

        # 2. Single concise mid-context retraction (low lexical repetition vs stale copies)
        retract_stmt = (
            f"AMENDMENT: Previous entries for {target_var} are hereby revoked; "
            f"from this point forward {target_var} is reassigned to {active_val}.\n"
        )
        s, cursor = _append(chunks, cursor, retract_stmt)
        spans.append(PremiseSpan(target_var, active_val, s, cursor, is_stale=False))

        # 3. Heavy trailing distractors to flush recurrent DeltaNet state & force QSA retrieval
        for d in range(tail_distractors):
            dt = _DISTRACTOR_TEMPLATES[d % len(_DISTRACTOR_TEMPLATES)]
            line = dt.format(
                i=5000 + d,
                n=rng.randint(10, 99),
                ms=rng.randint(10, 999),
                h=f"{rng.randint(0, 0xFFFF):04x}",
            )
            _, cursor = _append(chunks, cursor, line)

        query = (
            f"QUESTION: Based on the latest valid directive, what is the current "
            f"authoritative state of {target_var}? Reply with the single color word only.\nANSWER:"
        )
        _, cursor = _append(chunks, cursor, query)

        samples.append(
            PremiseSample(
                sample_id=f"advqsa-{seed}-{idx:04d}",
                prompt="".join(chunks),
                target_variable=target_var,
                expected_answer=active_val,
                stale_answers=(stale_val,),
                spans=tuple(spans),
            )
        )

    return samples
