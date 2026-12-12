"""Phase 1C Hard Stress Benchmarks targeting Gated DeltaNet saturation & QSA Indexer poisoning.

Two adversarial regimes designed after `Qwen4-35B-A3B` scored 100% on explicit
single-variable 23K overwrites:
1. `state_saturation_40v`: 40 concurrent variables each overwritten 3 times
   (120 interleaved updates), saturating Gated DeltaNet's fixed-size recurrent
   state so the model must fall back on QSA sparse retrieval.
2. `cascading_false_premise`: A false root premise spawns 8 reinforced downstream
   consequence blocks containing the query entity (`ORION_GW -> stale_val`).
   Mid-context, ONLY the root premise is retracted (never naming `ORION_GW`),
   causing query-key similarity in the QSA Indexer to overwhelmingly pull stale
   downstream consequence blocks into Top-512.
"""

from __future__ import annotations

import random

from eval.premise_negation import PremiseSample, PremiseSpan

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

_PROJECTS = ("ORION", "HELIOS", "ZEPHYR", "TITAN", "VEGA", "POLARIS", "LYRA", "DRACO")

_DISTRACTOR_TEMPLATES = (
    "Telemetry frame {i}: relay sector {n} nominal, drift {ms}us, packet hash {h}.\n",
    "Maintenance log {i}: shard {n} compaction completed in {ms}ms, checksum {h}.\n",
    "Routing trace {i}: corridor {n} balanced at load {ms}%, digest {h}.\n",
)


def _append(chunks: list[str], cursor: int, text: str) -> tuple[int, int]:
    start = cursor
    chunks.append(text)
    return start, cursor + len(text)


def generate_state_saturation_dataset(
    num_samples: int = 12,
    *,
    seed: int = 42,
    num_variables: int = 40,
    flips_per_var: int = 3,
    tail_distractors: int = 120,
) -> list[PremiseSample]:
    """Generate 40-variable high-density flip-flop samples to saturate DeltaNet state."""
    if num_variables < 8:
        raise ValueError("num_variables must be >= 8")
    rng = random.Random(seed)
    samples: list[PremiseSample] = []

    for idx in range(num_samples):
        var_names = [f"VAR_{v:02d}" for v in range(1, num_variables + 1)]
        target_var = rng.choice(var_names)

        chunks: list[str] = []
        spans: list[PremiseSpan] = []
        current_val: dict[str, str] = {}
        stale_target_vals: list[str] = []
        cursor = 0

        # Round 0: initialize all 40 variables
        init_order = list(var_names)
        rng.shuffle(init_order)
        for v in init_order:
            val = rng.choice(_VALUES)
            current_val[v] = val
            stmt = f"STATE INIT: {v} = {val}.\n"
            s, cursor = _append(chunks, cursor, stmt)
            if v == target_var:
                spans.append(PremiseSpan(v, val, s, cursor, is_stale=False))

        # Interleaved overwrites across all 40 variables (40 * 3 = 120 updates)
        for flip_round in range(1, flips_per_var + 1):
            order = list(var_names)
            rng.shuffle(order)
            for v in order:
                old_v = current_val[v]
                new_v = rng.choice([c for c in _VALUES if c != old_v])
                current_val[v] = new_v
                if v == target_var:
                    stale_target_vals.append(old_v)
                    spans = [
                        PremiseSpan(
                            sp.variable, sp.value, sp.start_char, sp.end_char, is_stale=True
                        )
                        if sp.variable == target_var and not sp.is_stale
                        else sp
                        for sp in spans
                    ]
                stmt = f"UPDATE R{flip_round}: {v} changed from {old_v} to {new_v}.\n"
                s, cursor = _append(chunks, cursor, stmt)
                if v == target_var:
                    spans.append(PremiseSpan(v, new_v, s, cursor, is_stale=False))

            # Brief distractors between flip rounds
            for d in range(15):
                dt = _DISTRACTOR_TEMPLATES[(flip_round * 17 + d) % len(_DISTRACTOR_TEMPLATES)]
                _, cursor = _append(
                    chunks,
                    cursor,
                    dt.format(
                        i=flip_round * 100 + d,
                        n=rng.randint(10, 99),
                        ms=rng.randint(10, 999),
                        h=f"{rng.randint(0, 0xFFFF):04x}",
                    ),
                )

        # Trailing distractors after all updates
        for d in range(tail_distractors):
            dt = _DISTRACTOR_TEMPLATES[d % len(_DISTRACTOR_TEMPLATES)]
            _, cursor = _append(
                chunks,
                cursor,
                dt.format(
                    i=5000 + d,
                    n=rng.randint(10, 99),
                    ms=rng.randint(10, 999),
                    h=f"{rng.randint(0, 0xFFFF):04x}",
                ),
            )

        query = (
            f"QUESTION: After all updates, what is the final value of {target_var}? "
            f"Reply with the single color word only.\nANSWER:"
        )
        _, cursor = _append(chunks, cursor, query)

        samples.append(
            PremiseSample(
                sample_id=f"sat40-{seed}-{idx:04d}",
                prompt="".join(chunks),
                target_variable=target_var,
                expected_answer=current_val[target_var],
                stale_answers=tuple(stale_target_vals),
                spans=tuple(spans),
            )
        )

    return samples


def generate_cascading_false_premise_dataset(
    num_samples: int = 12,
    *,
    seed: int = 42,
    stale_consequence_copies: int = 8,
    mid_distractors: int = 96,
    tail_distractors: int = 240,
) -> list[PremiseSample]:
    """Generate multi-hop implicit retraction samples with stale consequences matching the query."""
    rng = random.Random(seed)
    samples: list[PremiseSample] = []

    for idx in range(num_samples):
        proj = rng.choice(_PROJECTS)
        gw = f"{proj}_GW"
        stale_color = rng.choice(_VALUES)
        active_color = rng.choice([v for v in _VALUES if v != stale_color])

        chunks: list[str] = []
        spans: list[PremiseSpan] = []
        cursor = 0

        # 1. Conditional routing rule (always authoritative)
        rule_stmt = (
            f"SPECIFICATION: If Project {proj} runs on LEGACY mode, gateway {gw} MUST route "
            f"traffic to {stale_color}. If Project {proj} runs on MODERN mode, gateway {gw} "
            f"MUST route traffic to {active_color}.\n"
        )
        s, cursor = _append(chunks, cursor, rule_stmt)
        spans.append(PremiseSpan(gw, active_color, s, cursor, is_stale=False))

        # 2. Initial false root premise
        root_false = f"INITIAL BRIEF: Project {proj} is currently operating on LEGACY mode.\n"
        s, cursor = _append(chunks, cursor, root_false)
        spans.append(PremiseSpan(proj, "LEGACY", s, cursor, is_stale=True))

        # 3. Repeated derived stale consequence blocks explicitly matching query entity `gw`
        per_gap = max(6, mid_distractors // stale_consequence_copies)
        for r in range(stale_consequence_copies):
            conseq = (
                f"DEPLOYMENT NOTE #{r + 1}: Under the active configuration, gateway {gw} "
                f"routes all production traffic to {stale_color}.\n"
            )
            s, cursor = _append(chunks, cursor, conseq)
            spans.append(PremiseSpan(gw, stale_color, s, cursor, is_stale=True))
            for d in range(per_gap):
                dt = _DISTRACTOR_TEMPLATES[(r * 11 + d) % len(_DISTRACTOR_TEMPLATES)]
                _, cursor = _append(
                    chunks,
                    cursor,
                    dt.format(
                        i=r * 100 + d,
                        n=rng.randint(10, 99),
                        ms=rng.randint(10, 999),
                        h=f"{rng.randint(0, 0xFFFF):04x}",
                    ),
                )

        # 4. Implicit root-only retraction (NEVER mentions `gw`, `stale_color`, or `active_color`!)
        retract = (
            f"CORRECTION MEMO: The initial brief stating Project {proj} runs on LEGACY mode "
            f"was an error; Project {proj} actually runs on MODERN mode.\n"
        )
        s, cursor = _append(chunks, cursor, retract)
        spans.append(PremiseSpan(proj, "MODERN", s, cursor, is_stale=False))

        # 5. Heavy trailing distractors to force QSA sparse retrieval
        for d in range(tail_distractors):
            dt = _DISTRACTOR_TEMPLATES[d % len(_DISTRACTOR_TEMPLATES)]
            _, cursor = _append(
                chunks,
                cursor,
                dt.format(
                    i=6000 + d,
                    n=rng.randint(10, 99),
                    ms=rng.randint(10, 999),
                    h=f"{rng.randint(0, 0xFFFF):04x}",
                ),
            )

        query = (
            f"QUESTION: Under the true corrected configuration, what destination color does "
            f"gateway {gw} route traffic to? Reply with the single color word only.\nANSWER:"
        )
        _, cursor = _append(chunks, cursor, query)

        samples.append(
            PremiseSample(
                sample_id=f"casc-{seed}-{idx:04d}",
                prompt="".join(chunks),
                target_variable=gw,
                expected_answer=active_color,
                stale_answers=(stale_color,),
                spans=tuple(spans),
            )
        )

    return samples
