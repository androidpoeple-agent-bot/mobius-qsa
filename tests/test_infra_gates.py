"""Pre-flight tests for zero-trust gates, model registry, and Kaggle dispatcher."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mobius_qsa import ATTENTION_VARIANTS, HybridConfig, validate_variant
from scripts import check_anti_tamper, kaggle_dispatch, secret_guard, verify_ledger

ROOT = Path(__file__).resolve().parent.parent


def test_workflows_pass_zero_trust_audit() -> None:
    assert check_anti_tamper.audit_workflows(ROOT) == []


def test_secret_guard_clean_repo_and_catches_synthetic_token(tmp_path: Path) -> None:
    assert secret_guard.main() == 0
    leaked = tmp_path / "leaky.txt"
    leaked.write_text("token = KGAT_1234567890abcdef123456\n", encoding="utf-8")
    findings = secret_guard.scan_paths([leaked], tmp_path)
    assert any("Kaggle API token" in f for f in findings)


def test_ledger_verifier_rejects_invalid_and_accepts_valid(tmp_path: Path) -> None:
    valid = tmp_path / "run_ok.json"
    valid.write_text(
        json.dumps(
            {
                "run_id": "test-run-1",
                "phase": "phase2_ablation",
                "variant": "mobius_qsa",
                "commit_sha": "abcdef123456",
                "seed": 42,
                "hardware": "kaggle-t4",
                "config_hash": "0123456789abcdef",
                "metrics": {"exact_match_rate": 0.91},
                "timestamp_utc": "2026-12-11T13:45:00Z",
            }
        ),
        encoding="utf-8",
    )
    assert verify_ledger.verify_ledger_file(valid) == []

    bad = tmp_path / "run_bad.json"
    bad.write_text(json.dumps({"run_id": "missing-fields"}), encoding="utf-8")
    assert len(verify_ledger.verify_ledger_file(bad)) >= 1


def test_hybrid_config_and_registry() -> None:
    for variant in ATTENTION_VARIANTS:
        cfg = HybridConfig(variant=variant)
        assert cfg.total_layers == 8
    with pytest.raises(ValueError, match="Unknown attention variant"):
        validate_variant("nonexistent_variant")


def test_kaggle_dispatch_dry_run(tmp_path: Path) -> None:
    cfg_path = ROOT / "experiments" / "phase1_qwen4_diag.yaml"
    bundle = kaggle_dispatch.build_kernel_bundle(cfg_path, tmp_path)
    meta = json.loads((bundle / "kernel-metadata.json").read_text(encoding="utf-8"))
    manifest = json.loads((bundle / "dispatch_manifest.json").read_text(encoding="utf-8"))
    assert meta["id"] == "tinacherry/mobius-qsa-phase1-diag"
    assert meta["enable_gpu"] is True
    assert manifest["run_id"] == "phase1-qwen4-qsa-diag-v1"
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    runner_src = (bundle / "run_kernel.py").read_text(encoding="utf-8")
    ns: dict[str, object] = {}
    exec(compile(runner_src, "run_kernel.py", "exec"), ns)
    assert isinstance(ns["MANIFEST"], dict)
    assert (bundle / "run_kernel.py").is_file()
