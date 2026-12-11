"""CPU physics, mathematical invariant, and pipeline contract tests for Phase 2."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

from eval.premise_negation import generate_premise_negation_dataset
from mobius_qsa.data.premise_dataset import PremiseTokenizer, collate_padded_batch
from mobius_qsa.models.math_invariants import (
    cumulative_forgetting_bias,
    relative_forgetting_penalty,
    slotted_cumulative_phase,
    slotted_polarity_cosine,
)
from mobius_qsa.train.ablation_runner import build_variant_config
from scripts import kaggle_dispatch

ROOT = Path(__file__).resolve().parent.parent
HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_premise_tokenizer_and_batch_collation() -> None:
    samples = generate_premise_negation_dataset(
        num_samples=6, seed=42, num_variables=4, num_flips=2, distractors_per_step=4
    )
    tok = PremiseTokenizer.fit(samples)
    assert tok.vocab_size > 20

    encoded = [tok.encode_sample(s, block_size=4) for s in samples]
    for item in encoded:
        assert len(item.stale_block_ids) > 0
        assert item.input_ids[item.prompt_len] == item.answer_token_id

    inputs, targets, ans_pos = collate_padded_batch(encoded, tok.pad_id)
    assert len(inputs) == len(targets) == len(ans_pos) == 6
    for i, item in enumerate(encoded):
        assert targets[i][ans_pos[i]] == item.answer_token_id


def test_plan_a_zero_init_identity_and_slotted_isolation() -> None:
    # At gate_init_bias = -4.0, phase shift per step is near zero (near-identity)
    phi_init = slotted_cumulative_phase([-4.0, -4.0], [[1.0, 0.0], [1.0, 0.0]])
    cos_init = slotted_polarity_cosine(phi_init[1], phi_init[0], [1.0, 0.0])
    assert cos_init > 0.998

    # When retraction fires strongly on slot 0 (z = +20 -> sigmoid ~ 1 -> delta ~ pi),
    # slot 0 flips polarity to -1.0 while orthogonal slot 1 stays at +1.0.
    phi = slotted_cumulative_phase(
        [-20.0, 20.0, -20.0],
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
    )
    cos_target_slot = slotted_polarity_cosine(phi[2], phi[0], [1.0, 0.0])
    cos_other_slot = slotted_polarity_cosine(phi[2], phi[0], [0.0, 1.0])
    assert math.isclose(cos_target_slot, -1.0, abs_tol=1e-4)
    assert math.isclose(cos_other_slot, 1.0, abs_tol=1e-4)


def test_plan_b_forgetting_bias_is_monotonic_and_non_positive() -> None:
    cum_f = cumulative_forgetting_bias([-4.0, -4.0, 6.0, -4.0])
    assert all(f <= 0.0 for f in cum_f)
    for i in range(1, len(cum_f)):
        assert cum_f[i] <= cum_f[i - 1]
    # Query at pos 3 looking at stale key pos 1 (before forgetting gate at pos 2)
    stale_pen = relative_forgetting_penalty(cum_f, query_pos=3, key_pos=1)
    # Query at pos 3 looking at fresh key pos 3 (after forgetting gate at pos 2)
    fresh_pen = relative_forgetting_penalty(cum_f, query_pos=3, key_pos=3)
    assert stale_pen < -4.0
    assert math.isclose(fresh_pen, 0.0, abs_tol=1e-9)


def test_phase2_variant_configs_and_kaggle_bundles(tmp_path: Path) -> None:
    for variant in ("baseline", "global_flip", "mobius_qsa", "forgetting_indexer"):
        cfg = build_variant_config(variant, {"d_model": 128, "num_heads": 4, "head_dim": 32})
        assert cfg.total_layers == 8

    for yaml_name in ("phase2_hybrid_ablation.yaml", "phase2_hybrid_smoke.yaml"):
        cfg_path = ROOT / "experiments" / yaml_name
        bundle = kaggle_dispatch.build_kernel_bundle(cfg_path, tmp_path)
        meta = json.loads((bundle / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["id"] == "tinacherry/mobius-qsa-phase2-ablation"
        assert meta["title"] == "mobius-qsa-phase2-ablation"
        assert meta["machine_shape"] == "NvidiaTeslaT4"
        runner_src = (bundle / "run_kernel.py").read_text(encoding="utf-8")
        ns: dict[str, object] = {}
        exec(compile(runner_src, "run_kernel.py", "exec"), ns)
        assert isinstance(ns["MANIFEST"], dict)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in lightweight CPU sandbox")
def test_torch_3to1_hybrid_physics_preflight() -> None:
    from mobius_qsa.models.hybrid_qsa import run_torch_physics_preflight

    results = run_torch_physics_preflight(vocab_size=64)
    assert set(results.keys()) == {"baseline", "global_flip", "mobius_qsa", "forgetting_indexer"}
    for metrics in results.values():
        assert metrics["max_causal_diff"] < 1e-5


def test_phase2_tpu_v5e_kaggle_bundle(tmp_path: Path) -> None:
    cfg_path = ROOT / "experiments" / "phase2_tpu_v5e_smoke.yaml"
    bundle = kaggle_dispatch.build_kernel_bundle(cfg_path, tmp_path)
    meta = json.loads((bundle / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "tinacherry/mobius-qsa-phase2-tpu"
    assert meta["title"] == "mobius-qsa-phase2-tpu"
    assert meta["enable_gpu"] is False
    assert meta["enable_tpu"] is True
    assert meta["machine_shape"] == "TpuV5E8"
    runner_src = (bundle / "run_kernel.py").read_text(encoding="utf-8")
    ns: dict[str, object] = {}
    exec(compile(runner_src, "run_kernel.py", "exec"), ns)
    assert isinstance(ns["MANIFEST"], dict)
