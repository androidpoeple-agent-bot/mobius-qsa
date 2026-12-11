"""Phase 2 Native JAX / TPU v5e-8 Controlled 4-Variant Ablation Runner.

Uses `jax.lax.scan` for recurrent Gated DeltaNet layers (avoiding XLA Python-loop
unrolling overhead) and `jax.pmap` for 8-chip data parallelism on Kaggle `TpuV5E8`
(128 GiB aggregate HBM), with zero external optimizer dependencies (pure-JAX AdamW).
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
from mobius_qsa.train.ablation_runner import build_variant_config


def _init_linear(key: Any, in_dim: int, out_dim: int, *, bias: bool = False) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    scale = 1.0 / math.sqrt(in_dim)
    params: dict[str, Any] = {
        "w": jax.random.normal(key, (in_dim, out_dim), dtype=jnp.float32) * scale
    }
    if bias:
        params["b"] = jnp.zeros((out_dim,), dtype=jnp.float32)
    return params


def _init_model_params(key: Any, cfg: HybridConfig, vocab_size: int) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    keys = iter(jax.random.split(key, 64 * cfg.total_layers + 8))
    d = cfg.d_model
    ffn_h = ((int(d * 2.5) + 63) // 64) * 64
    idx_heads = 4
    idx_dim = min(64, cfg.head_dim)
    num_slots = min(cfg.num_topic_slots, cfg.head_dim // 2, idx_dim // 2)

    layers: list[dict[str, Any]] = []
    for _ in range(cfg.num_blocks):
        for _ in range(cfg.linear_layers_per_block):
            alpha_p = _init_linear(next(keys), d, cfg.num_heads, bias=True)
            alpha_p["b"] = jnp.full((cfg.num_heads,), 2.0, dtype=jnp.float32)
            beta_p = _init_linear(next(keys), d, cfg.num_heads, bias=True)
            beta_p["b"] = jnp.full((cfg.num_heads,), -1.0, dtype=jnp.float32)
            layers.append(
                {
                    "norm1": jnp.ones((d,), dtype=jnp.float32),
                    "q": _init_linear(next(keys), d, d),
                    "k": _init_linear(next(keys), d, d),
                    "v": _init_linear(next(keys), d, d),
                    "alpha": alpha_p,
                    "beta": beta_p,
                    "o": _init_linear(next(keys), d, d),
                    "norm2": jnp.ones((d,), dtype=jnp.float32),
                    "w_gate": _init_linear(next(keys), d, ffn_h),
                    "w_up": _init_linear(next(keys), d, ffn_h),
                    "w_down": _init_linear(next(keys), ffn_h, d),
                }
            )
        for _ in range(cfg.sparse_layers_per_block):
            qsa_p: dict[str, Any] = {
                "norm1": jnp.ones((d,), dtype=jnp.float32),
                "q": _init_linear(next(keys), d, cfg.num_heads * cfg.head_dim),
                "k": _init_linear(next(keys), d, cfg.num_kv_heads * cfg.head_dim),
                "v": _init_linear(next(keys), d, cfg.num_kv_heads * cfg.head_dim),
                "o": _init_linear(next(keys), cfg.num_heads * cfg.head_dim, d),
                "q_norm": jnp.ones((cfg.head_dim,), dtype=jnp.float32),
                "k_norm": jnp.ones((cfg.head_dim,), dtype=jnp.float32),
                "idx_q": _init_linear(next(keys), d, idx_heads * idx_dim),
                "idx_k": _init_linear(next(keys), d, idx_dim),
                "idx_k_norm": jnp.ones((idx_dim,), dtype=jnp.float32),
                "norm2": jnp.ones((d,), dtype=jnp.float32),
                "w_gate": _init_linear(next(keys), d, ffn_h),
                "w_up": _init_linear(next(keys), d, ffn_h),
                "w_down": _init_linear(next(keys), ffn_h, d),
            }
            if cfg.variant in ("global_flip", "mobius_qsa", "forgetting_indexer"):
                qsa_p["gate"] = {
                    "w": jnp.zeros((d, 1), dtype=jnp.float32),
                    "b": jnp.full((1,), cfg.gate_init_bias, dtype=jnp.float32),
                }
            if cfg.variant == "mobius_qsa":
                qsa_p["slot"] = _init_linear(next(keys), d, num_slots)
            layers.append(qsa_p)

    return {
        "embed": jax.random.normal(next(keys), (vocab_size, d), dtype=jnp.float32) * 0.02,
        "layers": layers,
        "final_norm": jnp.ones((d,), dtype=jnp.float32),
    }


def _count_params(tree: Any) -> int:
    import jax

    return int(sum(int(x.size) for x in jax.tree_util.tree_leaves(tree)))


def _build_forward_fn(cfg: HybridConfig) -> Any:
    import jax
    import jax.numpy as jnp

    idx_heads = 4
    idx_dim = min(64, cfg.head_dim)
    num_slots = min(cfg.num_topic_slots, cfg.head_dim // 2, idx_dim // 2)
    kv_group = cfg.num_heads // cfg.num_kv_heads
    layer_is_qsa: list[bool] = []
    for _ in range(cfg.num_blocks):
        layer_is_qsa.extend([False] * cfg.linear_layers_per_block)
        layer_is_qsa.extend([True] * cfg.sparse_layers_per_block)

    def rms_norm(x: Any, w: Any) -> Any:
        norm = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
        return x * norm * w

    def linear(x: Any, p: dict[str, Any]) -> Any:
        y = jnp.matmul(x, p["w"])
        if "b" in p:
            y = y + p["b"]
        return y

    def apply_rotary_2d(x: Any, cos: Any, sin: Any) -> Any:
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        return jnp.stack((out_even, out_odd), axis=-1).reshape(x.shape)

    def apply_polarity_phase(t: Any, phi: Any) -> Any:
        pol_dims = 2 * num_slots
        prefix = t[..., :-pol_dims]
        pol = t[..., -pol_dims:]
        cos = jnp.cos(phi)[:, None, :, :]
        sin = jnp.sin(phi)[:, None, :, :]
        return jnp.concatenate((prefix, apply_rotary_2d(pol, cos, sin)), axis=-1)

    def delta_net_layer(x: Any, p: dict[str, Any]) -> Any:
        bsz, seq_len, _ = x.shape
        q = linear(x, p["q"]).reshape(bsz, seq_len, cfg.num_heads, cfg.head_dim)
        k = linear(x, p["k"]).reshape(bsz, seq_len, cfg.num_heads, cfg.head_dim)
        v = linear(x, p["v"]).reshape(bsz, seq_len, cfg.num_heads, cfg.head_dim)
        q = q * jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
        k = k * jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)
        alpha = jax.nn.sigmoid(linear(x, p["alpha"]))  # [B, T, H]
        beta = jax.nn.sigmoid(linear(x, p["beta"]))  # [B, T, H]

        # Transpose to time-major [T, B, ...] for jax.lax.scan (zero XLA loop unroll)
        scan_in = (
            jnp.swapaxes(q, 0, 1),
            jnp.swapaxes(k, 0, 1),
            jnp.swapaxes(v, 0, 1),
            jnp.swapaxes(alpha, 0, 1),
            jnp.swapaxes(beta, 0, 1),
        )
        init_state = jnp.zeros((bsz, cfg.num_heads, cfg.head_dim, cfg.head_dim), dtype=jnp.float32)

        def step(state: Any, inp: Any) -> tuple[Any, Any]:
            qt, kt, vt, at, bt = inp
            pred_v = jnp.einsum("bhde,bhd->bhe", state, kt)
            delta = bt[..., None] * (vt - pred_v)
            new_state = at[..., None, None] * state + jnp.einsum("bhd,bhe->bhde", kt, delta)
            ot = jnp.einsum("bhde,bhd->bhe", new_state, qt)
            return new_state, ot

        _, ys = jax.lax.scan(step, init_state, scan_in)
        out = jnp.swapaxes(ys, 0, 1).reshape(bsz, seq_len, cfg.d_model)
        return linear(out, p["o"])

    def qsa_layer(x: Any, p: dict[str, Any]) -> tuple[Any, Any]:
        bsz, seq_len, _ = x.shape
        phi = None
        cum_f = None
        if cfg.variant != "baseline":
            gate_z = linear(x, p["gate"]).squeeze(-1)  # [B, T]
            if cfg.variant == "global_flip":
                delta = math.pi * jax.nn.sigmoid(gate_z)
                phi = jnp.broadcast_to(
                    jnp.cumsum(delta, axis=-1)[..., None], (bsz, seq_len, num_slots)
                )
            elif cfg.variant == "mobius_qsa":
                delta = (math.pi * jax.nn.sigmoid(gate_z))[..., None]
                slot_w = jax.nn.softmax(linear(x, p["slot"]), axis=-1)
                phi = jnp.cumsum(delta * slot_w, axis=1)
            else:
                alpha = jax.nn.sigmoid(gate_z)
                cum_f = jnp.cumsum(jnp.log(jnp.clip(1.0 - alpha, 1e-6, 1.0)), axis=-1)

        # Block-4 QSA Indexer
        num_full_blocks = seq_len // cfg.qsa_block_size
        causal = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
        if num_full_blocks <= cfg.qsa_topk_blocks or num_full_blocks == 0:
            tok_mask = jnp.broadcast_to(causal[None, :, :], (bsz, seq_len, seq_len))
            last_blocks = jnp.broadcast_to(
                jnp.arange(max(1, num_full_blocks))[None, :], (bsz, max(1, num_full_blocks))
            )
        else:
            idx_q = linear(x, p["idx_q"]).reshape(bsz, seq_len, idx_heads, idx_dim)
            idx_q = jnp.swapaxes(idx_q, 1, 2)
            idx_k = rms_norm(linear(x, p["idx_k"]), p["idx_k_norm"])[:, None, :, :]
            if phi is not None:
                idx_q = apply_polarity_phase(idx_q, phi)
                idx_k = apply_polarity_phase(idx_k, phi)

            trim = num_full_blocks * cfg.qsa_block_size
            blk_k = idx_k[:, :, :trim, :].reshape(
                bsz, 1, num_full_blocks, cfg.qsa_block_size, idx_dim
            )
            blk_k = jnp.mean(blk_k, axis=3)
            scores = jnp.matmul(idx_q, jnp.swapaxes(blk_k, -2, -1)) / math.sqrt(idx_dim)
            scores = jnp.mean(scores, axis=1)  # [B, T, N_blk]
            if cum_f is not None:
                blk_f = jnp.mean(
                    cum_f[:, :trim].reshape(bsz, num_full_blocks, cfg.qsa_block_size), axis=-1
                )
                scores = scores + (cum_f[:, :, None] - blk_f[:, None, :])

            q_pos = jnp.arange(seq_len)[:, None]
            blk_end = (jnp.arange(num_full_blocks) + 1) * cfg.qsa_block_size - 1
            blk_causal = q_pos >= blk_end[None, :]
            scores = jnp.where(blk_causal[None, :, :], scores, -1e9)

            k_sel = min(cfg.qsa_topk_blocks, num_full_blocks)
            _, topk_idx = jax.lax.top_k(scores, k_sel)  # [B, T, k_sel]
            one_hot = jax.nn.one_hot(topk_idx, num_full_blocks, dtype=jnp.bool_)
            blk_mask = jnp.any(one_hot, axis=2)  # [B, T, N_blk]
            tok_mask_trim = jnp.repeat(blk_mask, cfg.qsa_block_size, axis=2)
            if trim < seq_len:
                tail = jnp.ones((bsz, seq_len, seq_len - trim), dtype=jnp.bool_)
                tok_mask = jnp.concatenate((tok_mask_trim, tail), axis=2)
            else:
                tok_mask = tok_mask_trim
            eye = jnp.eye(seq_len, dtype=jnp.bool_)[None, :, :]
            tok_mask = (tok_mask | eye) & causal[None, :, :]
            last_blocks = topk_idx[:, -1, :]

        q = jnp.swapaxes(linear(x, p["q"]).reshape(bsz, seq_len, cfg.num_heads, cfg.head_dim), 1, 2)
        k = jnp.swapaxes(
            linear(x, p["k"]).reshape(bsz, seq_len, cfg.num_kv_heads, cfg.head_dim), 1, 2
        )
        v = jnp.swapaxes(
            linear(x, p["v"]).reshape(bsz, seq_len, cfg.num_kv_heads, cfg.head_dim), 1, 2
        )
        if cfg.qk_norm:
            q = rms_norm(q, p["q_norm"])
            k = rms_norm(k, p["k_norm"])

        half = cfg.head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (jnp.arange(half, dtype=jnp.float32) / half))
        angles = jnp.outer(jnp.arange(seq_len, dtype=jnp.float32), inv_freq)
        q = apply_rotary_2d(q, jnp.cos(angles), jnp.sin(angles))
        k = apply_rotary_2d(k, jnp.cos(angles), jnp.sin(angles))
        if phi is not None:
            q = apply_polarity_phase(q, phi)
            k = apply_polarity_phase(k, phi)

        if kv_group > 1:
            k = jnp.repeat(k, kv_group, axis=1)
            v = jnp.repeat(v, kv_group, axis=1)

        logits = jnp.matmul(q, jnp.swapaxes(k, -2, -1)) / math.sqrt(cfg.head_dim)
        if cum_f is not None:
            rel_f = cum_f[:, :, None] - cum_f[:, None, :]
            logits = logits + rel_f[:, None, :, :]
        logits = jnp.where(tok_mask[:, None, :, :], logits, -1e9)
        attn = jax.nn.softmax(logits, axis=-1)
        out = jnp.matmul(attn, v)
        out = jnp.swapaxes(out, 1, 2).reshape(bsz, seq_len, cfg.d_model)
        return linear(out, p["o"]), last_blocks

    def forward(params: dict[str, Any], input_ids: Any) -> tuple[Any, list[Any]]:
        x = params["embed"][input_ids]
        qsa_selected: list[Any] = []
        for is_qsa, lp in zip(layer_is_qsa, params["layers"], strict=True):
            h = rms_norm(x, lp["norm1"])
            if is_qsa:
                mixed, blk_ids = qsa_layer(h, lp)
                qsa_selected.append(blk_ids)
            else:
                mixed = delta_net_layer(h, lp)
            x = x + mixed
            h2 = rms_norm(x, lp["norm2"])
            ffn = linear(
                jax.nn.silu(linear(h2, lp["w_gate"])) * linear(h2, lp["w_up"]), lp["w_down"]
            )
            x = x + ffn
        logits = jnp.matmul(rms_norm(x, params["final_norm"]), params["embed"].T)
        return logits, qsa_selected

    return forward


def _train_and_eval_variant_jax(
    *,
    variant: str,
    params_cfg: dict[str, Any],
    seed: int,
    tokenizer: PremiseTokenizer,
    train_encoded: list[Any],
    eval_samples: list[Any],
    eval_encoded: list[Any],
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    n_devices = jax.local_device_count()
    cfg = build_variant_config(variant, params_cfg)
    model_params = _init_model_params(jax.random.PRNGKey(seed), cfg, tokenizer.vocab_size)
    param_count = _count_params(model_params)
    forward = _build_forward_fn(cfg)

    train_steps = int(params_cfg.get("train_steps", 200))
    batch_size = max(n_devices, int(params_cfg.get("batch_size", 16)))
    batch_size = (batch_size // n_devices) * n_devices
    per_dev_bs = batch_size // n_devices
    lr = float(params_cfg.get("learning_rate", 4e-4))
    ans_weight = float(params_cfg.get("answer_loss_weight", 4.0))

    # Fixed padded sequence length so XLA compiles the training graph ONCE
    max_seq = max(len(item.input_ids) - 1 for item in train_encoded)
    max_seq = ((max_seq + 7) // 8) * 8

    def loss_fn(p: Any, inp: Any, tgt: Any, ans_pos: Any, ans_tgt: Any) -> Any:
        logits, _ = forward(p, inp)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        valid = tgt >= 0
        safe_tgt = jnp.where(valid, tgt, 0)
        tok_nll = -jnp.take_along_axis(log_probs, safe_tgt[..., None], axis=-1).squeeze(-1)
        lm_loss = jnp.sum(tok_nll * valid) / jnp.maximum(jnp.sum(valid), 1.0)

        b_idx = jnp.arange(inp.shape[0])
        ans_log_probs = log_probs[b_idx, ans_pos]
        ans_loss = -jnp.mean(ans_log_probs[b_idx, ans_tgt])
        return lm_loss + ans_weight * ans_loss

    grad_fn = jax.value_and_grad(loss_fn)

    def adamw_step(
        p: Any,
        m: Any,
        v: Any,
        step_idx: Any,
        inp: Any,
        tgt: Any,
        ans_pos: Any,
        ans_tgt: Any,
        cur_lr: Any,
    ) -> tuple[Any, Any, Any, Any]:
        loss, grads = grad_fn(p, inp, tgt, ans_pos, ans_tgt)
        loss = jax.lax.pmean(loss, axis_name="batch")
        grads = jax.lax.pmean(grads, axis_name="batch")

        # Global gradient norm clip (1.0)
        sq_norm = sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads))
        clip_scale = jnp.minimum(1.0, 1.0 / (jnp.sqrt(sq_norm) + 1e-6))
        grads = jax.tree_util.tree_map(lambda g: g * clip_scale, grads)

        b1, b2, wd = 0.9, 0.999, 0.01
        new_m = jax.tree_util.tree_map(lambda mi, g: b1 * mi + (1.0 - b1) * g, m, grads)
        new_v = jax.tree_util.tree_map(lambda vi, g: b2 * vi + (1.0 - b2) * (g * g), v, grads)
        m_hat = jax.tree_util.tree_map(lambda mi: mi / (1.0 - b1**step_idx), new_m)
        v_hat = jax.tree_util.tree_map(lambda vi: vi / (1.0 - b2**step_idx), new_v)
        new_p = jax.tree_util.tree_map(
            lambda pi, mh, vh: pi - cur_lr * (mh / (jnp.sqrt(vh) + 1e-8) + wd * pi),
            p,
            m_hat,
            v_hat,
        )
        return new_p, new_m, new_v, loss

    p_train_step = jax.pmap(adamw_step, axis_name="batch")
    rep_p = jax.device_put_replicated(model_params, jax.local_devices())
    rep_m = jax.tree_util.tree_map(jnp.zeros_like, rep_p)
    rep_v = jax.tree_util.tree_map(jnp.zeros_like, rep_p)

    rng = random.Random(seed)
    t0 = time.time()
    last_loss = 0.0

    for step in range(1, train_steps + 1):
        batch = [rng.choice(train_encoded) for _ in range(batch_size)]
        inp_l, tgt_l, ans_p = collate_padded_batch(batch, tokenizer.pad_id)
        for i in range(batch_size):
            pad_more = max_seq - len(inp_l[i])
            if pad_more > 0:
                inp_l[i].extend([tokenizer.pad_id] * pad_more)
                tgt_l[i].extend([-100] * pad_more)

        inp_arr = jnp.asarray(inp_l, dtype=jnp.int32).reshape(n_devices, per_dev_bs, max_seq)
        tgt_arr = jnp.asarray(tgt_l, dtype=jnp.int32).reshape(n_devices, per_dev_bs, max_seq)
        ans_p_arr = jnp.asarray(ans_p, dtype=jnp.int32).reshape(n_devices, per_dev_bs)
        ans_t_arr = jnp.asarray([b.answer_token_id for b in batch], dtype=jnp.int32).reshape(
            n_devices, per_dev_bs
        )

        warmup = max(1, train_steps // 10)
        if step <= warmup:
            scale = step / warmup
        else:
            prog = (step - warmup) / max(1, train_steps - warmup)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        cur_lr = jnp.full((n_devices,), lr * scale, dtype=jnp.float32)
        step_arr = jnp.full((n_devices,), float(step), dtype=jnp.float32)

        rep_p, rep_m, rep_v, loss = p_train_step(
            rep_p, rep_m, rep_v, step_arr, inp_arr, tgt_arr, ans_p_arr, ans_t_arr, cur_lr
        )
        last_loss = float(loss[0])
        if step % max(1, train_steps // 4) == 0 or step == train_steps:
            print(
                f"[Phase 2 TPU][{variant}] step {step}/{train_steps} loss={last_loss:.4f}",
                flush=True,
            )

    # Pull single copy of trained params for deterministic eval
    trained_p = jax.tree_util.tree_map(lambda x: x[0], rep_p)
    jit_eval = jax.jit(forward)

    eval_max_len = max(item.prompt_len for item in eval_encoded)
    eval_max_len = ((eval_max_len + 7) // 8) * 8

    predictions: list[str] = []
    indexer_poison_rates: list[float] = []
    for item in eval_encoded:
        prompt_ids = list(item.input_ids[: item.prompt_len])
        pad_len = eval_max_len - len(prompt_ids)
        if pad_len > 0:
            prompt_ids.extend([tokenizer.pad_id] * pad_len)
        inp = jnp.asarray([prompt_ids], dtype=jnp.int32)
        logits, qsa_blks = jit_eval(trained_p, inp)
        pred_id = int(jnp.argmax(logits[0, item.prompt_len - 1]))
        predictions.append(tokenizer.id_to_token[pred_id])

        if qsa_blks and item.stale_block_ids:
            layer_rates = [
                compute_indexer_poison_rate(
                    [int(b) for b in blks[0].tolist()],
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
        "params": param_count,
        "train_steps": train_steps,
        "global_batch_size": batch_size,
        "final_loss": round(last_loss, 4),
        "exact_match_rate": round(summary.exact_match_rate, 4),
        "stale_poison_rate": round(summary.stale_poison_rate, 4),
        "other_error_rate": round(summary.other_error_rate, 4),
        "indexer_poison_rate": round(sum(indexer_poison_rates) / len(indexer_poison_rates), 4)
        if indexer_poison_rates
        else 0.0,
        "wall_time_sec": round(elapsed, 2),
    }


def main(argv: list[str] | None = None) -> int:
    import jax

    parser = argparse.ArgumentParser(description="Mobius-QSA Phase 2 JAX TPU v5e-8 Runner")
    parser.add_argument("--manifest", type=Path, help="Path to dispatch_manifest.json")
    parser.add_argument("--output-dir", type=Path, default=Path("."), help="Output directory")
    args = parser.parse_args(argv)

    manifest: dict[str, Any] = {}
    if args.manifest and args.manifest.is_file():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    params = dict(manifest.get("params", {}))
    run_id = str(manifest.get("run_id", "phase2-tpu-v5e-local"))
    phase = str(manifest.get("phase", "phase2_ablation"))
    variant = str(manifest.get("variant", "all_4_variants"))
    commit_sha = str(manifest.get("commit_sha", "0000000"))
    config_hash = str(manifest.get("config_hash", "local"))
    seed = int(manifest.get("seed", 42))

    devices = jax.local_devices()
    hw = f"{len(devices)}x {devices[0].device_kind}"
    print(f"[Phase 2 TPU] JAX backend={jax.default_backend()} | Hardware={hw}", flush=True)

    variants = list(
        params.get("variants", ["baseline", "global_flip", "mobius_qsa", "forgetting_indexer"])
    )
    for v in variants:
        validate_variant(v)

    train_samples = generate_premise_negation_dataset(
        num_samples=int(params.get("train_samples", 256)),
        seed=seed,
        num_variables=int(params.get("num_variables", 6)),
        num_flips=int(params.get("num_flips", 3)),
        distractors_per_step=int(params.get("distractors_per_step", 16)),
    )
    eval_samples = generate_premise_negation_dataset(
        num_samples=int(params.get("eval_samples", 64)),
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
    for v in variants:
        variant_results[v] = _train_and_eval_variant_jax(
            variant=v,
            params_cfg=params,
            seed=seed,
            tokenizer=tokenizer,
            train_encoded=train_encoded,
            eval_samples=eval_samples,
            eval_encoded=eval_encoded,
        )

    metrics: dict[str, Any] = {
        "backend": f"jax_{jax.default_backend()}",
        "vocab_size": tokenizer.vocab_size,
        "train_samples": len(train_samples),
        "eval_samples": len(eval_samples),
        "variants": variant_results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": run_id,
        "phase": phase,
        "variant": variant,
        "commit_sha": commit_sha,
        "seed": seed,
        "hardware": hw,
        "config_hash": config_hash,
        "metrics": metrics,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out_path = args.output_dir / f"{run_id}.json"
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Phase 2 TPU] Ledger written to: {out_path}", flush=True)
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
