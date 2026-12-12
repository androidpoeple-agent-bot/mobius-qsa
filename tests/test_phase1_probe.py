"""Unit and physics tests for Phase 1 Qwen4-35B-A3B QSA diagnostic probe."""

from __future__ import annotations

import json
from pathlib import Path

from eval.adversarial_qsa_stress import generate_adversarial_qsa_stress_dataset
from eval.cascading_saturation_stress import (
    generate_cascading_false_premise_dataset,
    generate_state_saturation_dataset,
)
from eval.premise_negation import generate_premise_negation_dataset
from mobius_qsa.probes.qwen4_diag import (
    _extract_first_answer_line,
    _has_cuda_device_output,
    align_stale_blocks,
    main,
    oracle_redact_stale_spans,
    run_proxy_qsa_probe,
    select_gguf_quant,
)
from scripts.kaggle_dispatch import build_kernel_bundle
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


def test_extract_first_answer_line_handles_leading_newlines() -> None:
    assert _extract_first_answer_line("\n\n  cobalt.\nExplanation: ...") == "cobalt"
    assert _extract_first_answer_line("  amber  ") == "amber"
    assert _extract_first_answer_line("\n   \n") == ""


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


def test_phase1c_state_saturation_and_cascading_false_premise() -> None:
    sat_samples = generate_state_saturation_dataset(
        num_samples=2,
        seed=42,
        num_variables=40,
        flips_per_var=3,
        tail_distractors=20,
    )
    assert len(sat_samples) == 2
    for sample in sat_samples:
        stale_spans = [sp for sp in sample.spans if sp.is_stale]
        active_spans = [sp for sp in sample.spans if not sp.is_stale]
        assert len(stale_spans) == 3
        assert len(active_spans) == 1
        redacted = oracle_redact_stale_spans(sample)
        assert sample.expected_answer in redacted
        for sp in stale_spans:
            assert sample.prompt[sp.start_char : sp.end_char] not in redacted

    casc_samples = generate_cascading_false_premise_dataset(
        num_samples=2,
        seed=42,
        stale_consequence_copies=8,
        mid_distractors=48,
        tail_distractors=40,
    )
    assert len(casc_samples) == 2
    for sample in casc_samples:
        stale_spans = [sp for sp in sample.spans if sp.is_stale]
        active_spans = [sp for sp in sample.spans if not sp.is_stale]
        assert len(stale_spans) == 9
        assert len(active_spans) == 2
        redacted = oracle_redact_stale_spans(sample)
        assert "SPECIFICATION:" in redacted
        assert "CORRECTION MEMO:" in redacted
        assert "INITIAL BRIEF:" not in redacted
        assert "DEPLOYMENT NOTE #1:" not in redacted
        assert sample.expected_answer in redacted


def test_phase1c_yaml_builds_valid_kaggle_bundle(tmp_path: Path) -> None:
    cfg_path = Path("experiments/phase1c_qwen4_hard.yaml")
    bundle = build_kernel_bundle(cfg_path, tmp_path)
    meta = json.loads((bundle / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "tinacherry/mobius-qsa-phase1c-hard"
    assert meta["title"] == "mobius-qsa-phase1c-hard"
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert (bundle / "run_kernel.py").is_file()
    manifest = json.loads((bundle / "dispatch_manifest.json").read_text(encoding="utf-8"))
    assert manifest["params"]["stress_mode"] == "phase1c_hard"
