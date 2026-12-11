"""Phase 2 Controlled 4-Variant Ablation Runner for Mobius-QSA.

Trains `baseline`, `global_flip`, `mobius_qsa`, and `forgetting_indexer` from
scratch under identical seeds, datasets, and optimizer schedules on Kaggle GPU,
evaluates them on the immutable `eval/premise_negation.py` benchmark, and writes
a strict SSOT ledger JSON verified by `scripts/verify_ledger.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.metrics import compute_eval_summary, compute_indexer_poison_rate
from eval.premise_negation import generate_premise_negation_dataset
from mobius_qsa.data.premise_dataset import PremiseTokenizer, collate_padded_batch
from mobius_qsa.registry import HybridConfig, validate_variant


def build_variant_config(variant: str, params: dict[str, Any]) -> HybridConfig:
    """Construct a validated HybridConfig for a single ablation variant."""
    validate_variant(variant)
    return HybridConfig(
        variant=variant,
        num_blocks=int(params.get("num_blocks", 2)),
        linear_layers_per_block=int(params.get("linear_layers_per_block", 3)),
        sparse_layers_per_block=int(params.get("sparse_layers_per_block", 1)),
        d_model=int(params.get("d_model", 256)),
        num_heads=int(params.get("num_heads", 8)),
        num_kv_heads=int(params.get("num_kv_heads", 2)),
        head_dim=int(params.get("head_dim", 32)),
        qsa_block_size=int(params.get("qsa_block_size", 4)),
        qsa_topk_blocks=int(params.get("qsa_topk_blocks", 32)),
        qk_norm=bool(params.get("qk_norm", True)),
        num_topic_slots=int(params.get("num_topic_slots", 8)),
        gate_init_bias=float(params.get("gate_init_bias", -4.0)),
    )


def _train_and_eval_variant(
    *,
    variant: str,
    params: dict[str, Any],
    seed: int,
    tokenizer: PremiseTokenizer,
    train_encoded: list[Any],
    eval_samples: list[Any],
    eval_encoded: list[Any],
) -> dict[str, Any]:
    """Train a single variant and return exact benchmark + QSA Indexer poisoning metrics."""
    import torch
    import torch.nn.functional as F

    from mobius_qsa.models.hybrid_qsa import MobiusQSAHybridLM

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = build_variant_config(variant, params)
    model = MobiusQSAHybridLM(cfg, vocab_size=tokenizer.vocab_size).to(device)

    train_steps = int(params.get("train_steps", 400))
    batch_size = int(params.get("batch_size", 8))
    lr = float(params.get("learning_rate", 3e-4))
    answer_loss_weight = float(params.get("answer_loss_weight", 4.0))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    t0 = time.time()
    last_loss = 0.0

    model.train()
    for step in range(1, train_steps + 1):
        batch = [rng.choice(train_encoded) for _ in range(batch_size)]
        inp_list, tgt_list, ans_pos = collate_padded_batch(batch, tokenizer.pad_id)
        inp = torch.tensor(inp_list, dtype=torch.long, device=device)
        tgt = torch.tensor(tgt_list, dtype=torch.long, device=device)

        # Cosine LR decay with 10% linear warmup
        warmup = max(1, train_steps // 10)
        if step <= warmup:
            scale = step / warmup
        else:
            progress = (step - warmup) / max(1, train_steps - warmup)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = lr * scale

        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(inp)
        lm_loss = F.cross_entropy(
            logits.reshape(-1, tokenizer.vocab_size),
            tgt.reshape(-1),
            ignore_index=-100,
        )

        # Upweight final authoritative answer prediction
        ans_logits = torch.stack([logits[b, p] for b, p in enumerate(ans_pos)], dim=0)
        ans_targets = torch.tensor(
            [item.answer_token_id for item in batch],
            dtype=torch.long,
            device=device,
        )
        ans_loss = F.cross_entropy(ans_logits, ans_targets)
        loss = lm_loss + answer_loss_weight * ans_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_loss = float(loss.item())

        if step % max(1, train_steps // 4) == 0 or step == train_steps:
            print(
                f"[Phase 2][{variant}] step {step}/{train_steps} loss={last_loss:.4f}",
                flush=True,
            )

    # Deterministic evaluation on held-out premise-negation benchmark
    model.eval()
    predictions: list[str] = []
    indexer_poison_rates: list[float] = []
    with torch.no_grad():
        for item in eval_encoded:
            prompt_ids = item.input_ids[: item.prompt_len]
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            logits, qsa_blks = model(inp, return_indexer_blocks=True)
            pred_id = int(logits[0, -1].argmax(dim=-1).item())
            predictions.append(tokenizer.id_to_token[pred_id])

            if qsa_blks and item.stale_block_ids:
                layer_rates = [
                    compute_indexer_poison_rate(
                        blks[0].detach().cpu().tolist(),
                        set(item.stale_block_ids),
                    )
                    for blks in qsa_blks
                ]
                indexer_poison_rates.append(sum(layer_rates) / len(layer_rates))

    summary = compute_eval_summary(
        predictions,
        [s.expected_answer for s in eval_samples],
        [s.stale_answers for s in eval_samples],
    )
    elapsed = time.time() - t0
    return {
        "params": model.count_parameters(),
        "train_steps": train_steps,
        "final_loss": round(last_loss, 4),
        "exact_match_rate": round(summary.exact_match_rate, 4),
        "stale_poison_rate": round(summary.stale_poison_rate, 4),
        "other_error_rate": round(summary.other_error_rate, 4),
        "indexer_poison_rate": round(sum(indexer_poison_rates) / len(indexer_poison_rates), 4)
        if indexer_poison_rates
        else 0.0,
        "wall_time_sec": round(elapsed, 2),
    }


def run_ablation_suite(
    *,
    params: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], str]:
    """Run all configured variants under identical data and seed."""
    import torch

    variants = list(
        params.get("variants", ["baseline", "global_flip", "mobius_qsa", "forgetting_indexer"])
    )
    for v in variants:
        validate_variant(v)

    train_samples = generate_premise_negation_dataset(
        num_samples=int(params.get("train_samples", 512)),
        seed=seed,
        num_variables=int(params.get("num_variables", 6)),
        num_flips=int(params.get("num_flips", 3)),
        distractors_per_step=int(params.get("distractors_per_step", 16)),
    )
    eval_samples = generate_premise_negation_dataset(
        num_samples=int(params.get("eval_samples", 128)),
        seed=seed + 1000,
        num_variables=int(params.get("num_variables", 6)),
        num_flips=int(params.get("num_flips", 3)),
        distractors_per_step=int(params.get("distractors_per_step", 16)),
    )

    tokenizer = PremiseTokenizer.fit([*train_samples, *eval_samples])
    block_size = int(params.get("qsa_block_size", 4))
    train_encoded = [tokenizer.encode_sample(s, block_size=block_size) for s in train_samples]
    eval_encoded = [tokenizer.encode_sample(s, block_size=block_size) for s in eval_samples]

    variant_results: dict[str, Any] = {}
    for variant in variants:
        variant_results[variant] = _train_and_eval_variant(
            variant=variant,
            params=params,
            seed=seed,
            tokenizer=tokenizer,
            train_encoded=train_encoded,
            eval_samples=eval_samples,
            eval_encoded=eval_encoded,
        )

    if torch.cuda.is_available():
        hw = f"{torch.cuda.device_count()}x {torch.cuda.get_device_name(0)}"
    else:
        hw = "CPU"

    metrics: dict[str, Any] = {
        "vocab_size": tokenizer.vocab_size,
        "train_samples": len(train_samples),
        "eval_samples": len(eval_samples),
        "variants": variant_results,
    }
    return metrics, hw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mobius-QSA Phase 2 Controlled Ablation Runner")
    parser.add_argument("--manifest", type=Path, help="Path to dispatch_manifest.json")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory to write SSOT ledger JSON",
    )
    parser.add_argument(
        "--dry-run-physics",
        action="store_true",
        help="Run fast CPU physics preflight without full training",
    )
    args = parser.parse_args(argv)

    manifest: dict[str, Any] = {}
    if args.manifest and args.manifest.is_file():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    params = dict(manifest.get("params", {}))
    run_id = str(manifest.get("run_id", "phase2-hybrid-ablation-local"))
    phase = str(manifest.get("phase", "phase2_ablation"))
    variant = str(manifest.get("variant", "all_4_variants"))
    commit_sha = str(manifest.get("commit_sha", "0000000"))
    config_hash = str(manifest.get("config_hash", "local"))
    seed = int(manifest.get("seed", 42))

    if args.dry_run_physics:
        from mobius_qsa.models.hybrid_qsa import run_torch_physics_preflight

        metrics = run_torch_physics_preflight()
        hardware = "CPU (torch_physics_preflight)"
    else:
        metrics, hardware = run_ablation_suite(params=params, seed=seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": run_id,
        "phase": phase,
        "variant": variant,
        "commit_sha": commit_sha,
        "seed": seed,
        "hardware": hardware,
        "config_hash": config_hash,
        "metrics": metrics,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out_path = args.output_dir / f"{run_id}.json"
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Phase 2] Ledger written to: {out_path}", flush=True)
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
