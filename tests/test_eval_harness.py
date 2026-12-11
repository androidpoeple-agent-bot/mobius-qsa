"""Unit tests for the immutable counterfactual premise-negation evaluation harness."""

from __future__ import annotations

import pytest

from eval import (
    compute_eval_summary,
    compute_indexer_poison_rate,
    generate_premise_negation_dataset,
)


def test_dataset_is_deterministic() -> None:
    ds_a = generate_premise_negation_dataset(num_samples=8, seed=123, num_variables=4, num_flips=2)
    ds_b = generate_premise_negation_dataset(num_samples=8, seed=123, num_variables=4, num_flips=2)
    assert ds_a == ds_b
    assert len(ds_a) == 8


def test_spans_match_prompt_and_separate_stale_from_active() -> None:
    samples = generate_premise_negation_dataset(
        num_samples=6, seed=7, num_variables=4, num_flips=3, distractors_per_step=2
    )
    for sample in samples:
        target_spans = [sp for sp in sample.spans if sp.variable == sample.target_variable]
        active = [sp for sp in target_spans if not sp.is_stale]
        stale = [sp for sp in target_spans if sp.is_stale]
        assert len(active) == 1
        assert len(stale) == 3
        assert active[0].value == sample.expected_answer
        for sp in sample.spans:
            excerpt = sample.prompt[sp.start_char : sp.end_char]
            assert sp.variable in excerpt
            assert sp.value in excerpt


def test_eval_summary_distinguishes_exact_poison_and_other() -> None:
    summary = compute_eval_summary(
        predictions=["emerald", "crimson", "unknown_token"],
        expected=["emerald", "emerald", "emerald"],
        stale_sets=[("crimson",), ("crimson",), ("crimson",)],
    )
    assert summary.total == 3
    assert summary.exact_match_rate == pytest.approx(1 / 3)
    assert summary.stale_poison_rate == pytest.approx(1 / 3)
    assert summary.other_error_rate == pytest.approx(1 / 3)


def test_indexer_poison_rate() -> None:
    assert compute_indexer_poison_rate([1, 4, 9], {4, 10}) == pytest.approx(0.5)
    assert compute_indexer_poison_rate([1, 2], set()) == 0.0
