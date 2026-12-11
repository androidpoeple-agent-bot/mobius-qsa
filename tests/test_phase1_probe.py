"""Unit and physics tests for Phase 1 Qwen4-35B-A3B QSA diagnostic probe."""

from __future__ import annotations

from pathlib import Path

from eval.adversarial_qsa_stress import generate_adversarial_qsa_stress_dataset
from eval.premise_negation import generate_premise_negation_dataset
from mobius_qsa.probes.qwen4_diag import (
    _has_cuda_device_output,
    align_stale_blocks,
    main,
    oracle_redact_stale_spans,
    run_proxy_qsa_probe,
    select_gguf_quant,
)
from scripts.verify_ledger import verify_ledger_file


def test_oracle_redaction_removes_stale_premises_and_keeps_active() -> None:
    samples = generate_premise_negation_dataset(
        num_samples=4, seed=11, num_variables=4, num_flips=2
    )
    for sample in samples:
        redacted = oracle_redact_stale_spans(sample)
        assert sample.expected_answer in redacted
        assert "retracted historical record purged by oracle gate" in redacted
        for sp in sample.spans:
            if sp.is_stale:
                original_line = sample.prompt[sp.start_char : sp.end_char]
                assert original_line not in redacted


def test_align_stale_blocks_returns_nonempty_block_ids() -> None:
    sample = generate_premise_negation_dataset(num_samples=1, seed=7, num_variables=3, num_flips=2)[
        0
    ]
    offsets = [(i, i + 4) for i in range(0, len(sample.prompt), 4)]
    blocks = align_stale_blocks(sample, offsets, block_size=4)
    assert len(blocks) > 0


def test_proxy_qsa_probe_and_ledger_schema(tmp_path: Path) -> None:
    metrics = run_proxy_qsa_probe(seed=42, num_samples=8, num_variables=4, num_flips=2)
    assert metrics["oracle_indexer_poison_rate"] == 0.0
    assert metrics["oracle_exact_match_rate"] == 1.0
    assert metrics["raw_indexer_poison_rate"] >= metrics["oracle_indexer_poison_rate"]

    rc = main(["--backend", "proxy_qsa", "--output-dir", str(tmp_path)])
    assert rc == 0
    ledger_files = list(tmp_path.glob("*.json"))
    assert len(ledger_files) == 1
    assert verify_ledger_file(ledger_files[0]) == []


def test_select_gguf_quant_hardware_tiers() -> None:
    assert select_gguf_quant(30.0) == "UD-IQ4_XS"
    assert select_gguf_quant(16.0) == "UD-IQ2_XXS"
    assert select_gguf_quant(16.0, override="UD-IQ3_XXS") == "UD-IQ3_XXS"


def test_has_cuda_device_output_detection() -> None:
    assert _has_cuda_device_output("Available devices:\n  CUDA0: Tesla T4\n  CUDA1: Tesla T4")
    assert not _has_cuda_device_output("Available devices:\n  CPU: x86_64")


def test_adversarial_qsa_stress_spans_and_oracle_redaction() -> None:
    samples = generate_adversarial_qsa_stress_dataset(
        num_samples=2,
        seed=42,
        stale_reinforcements=6,
        mid_distractors=30,
        tail_distractors=60,
    )
    assert len(samples) == 2
    for sample in samples:
        stale_spans = [sp for sp in sample.spans if sp.is_stale]
        active_spans = [sp for sp in sample.spans if not sp.is_stale]
        assert len(stale_spans) == 6
        assert len(active_spans) == 1
        redacted = oracle_redact_stale_spans(sample)
        assert sample.expected_answer in redacted
        assert sample.stale_answers[0] not in redacted
