"""3:1 Hybrid Gated DeltaNet + Qwen Sparse Attention (QSA) architecture for Phase 2 ablations.

Implements a 1:1 scaled-down Qwen4-style 3:1 hybrid causal LM supporting four
controlled variants under identical parameter budgets and initialization:
- `baseline`: Standard 3:1 Gated DeltaNet + block-4 QSA.
- `global_flip`: Rank-1 global query phase flip (Su Jianlin critique control).
- `mobius_qsa`: Plan A — slotted cumulative contextual phase modulation on the
  low-frequency polarity subspace of both QSA Indexer and QSA attention.
- `forgetting_indexer`: Plan B — O(1) cumulative scalar log-forgetting bias
  injected into QSA Indexer block scores and QSA attention logits.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mobius_qsa.registry import HybridConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, d_model: int, hidden_mult: float = 2.5) -> None:
        super().__init__()
        hidden = int(d_model * hidden_mult)
        hidden = ((hidden + 63) // 64) * 64
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def _apply_rotary_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 2D rotary rotation to pairs along the last dimension."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def _standard_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    return angles.cos().to(dtype), angles.sin().to(dtype)


class GatedDeltaNetLayer(nn.Module):
    """Recurrent Gated DeltaNet linear-attention layer (3 of every 4 layers in Qwen4)."""

    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.d_model = config.d_model

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.alpha_proj = nn.Linear(self.d_model, self.num_heads, bias=True)
        self.beta_proj = nn.Linear(self.d_model, self.num_heads, bias=True)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        # Initialize decay gate close to 1 (retain) and write gate moderate
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)

        q = F.normalize(q, p=2.0, dim=-1)
        k = F.normalize(k, p=2.0, dim=-1)
        alpha = torch.sigmoid(self.alpha_proj(x))  # [B, T, H]
        beta = torch.sigmoid(self.beta_proj(x))  # [B, T, H]

        state = x.new_zeros((bsz, self.num_heads, self.head_dim, self.head_dim))
        outputs: list[torch.Tensor] = []

        for t in range(seq_len):
            qt = q[:, t]  # [B, H, D]
            kt = k[:, t]
            vt = v[:, t]
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
            bt = beta[:, t].unsqueeze(-1)  # [B, H, 1]

            # Delta-rule update: S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1}^T k_t) k_t^T
            pred_v = torch.einsum("bhde,bhd->bhe", state, kt)
            delta = bt * (vt - pred_v)
            state = at * state + torch.einsum("bhd,bhe->bhde", kt, delta)
            ot = torch.einsum("bhde,bhd->bhe", state, qt)
            outputs.append(ot)

        out = torch.stack(outputs, dim=1).reshape(bsz, seq_len, self.d_model)
        return self.o_proj(out)


class QwenSparseAttentionLayer(nn.Module):
    """Qwen4-style QSA layer with block-4 MQA Indexer and pluggable Möbius/Forgetting modulation."""

    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        self.config = config
        self.variant = config.variant
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.kv_group_size = self.num_heads // self.num_kv_heads
        self.block_size = config.qsa_block_size
        self.topk_blocks = config.qsa_topk_blocks
        self.indexer_heads = 4
        self.indexer_dim = min(64, config.head_dim)

        # Main GQA projections
        self.q_proj = nn.Linear(config.d_model, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim) if config.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if config.qk_norm else nn.Identity()

        # QSA Block-4 MQA Indexer (4 Q heads, 1 shared K head)
        self.idx_q_proj = nn.Linear(
            config.d_model, self.indexer_heads * self.indexer_dim, bias=False
        )
        self.idx_k_proj = nn.Linear(config.d_model, self.indexer_dim, bias=False)
        self.idx_k_norm = RMSNorm(self.indexer_dim)

        # Variant-specific premise-erasure modulation heads (zero-init via bias = -4.0)
        self.num_slots = min(config.num_topic_slots, self.head_dim // 2, self.indexer_dim // 2)
        if self.variant in ("global_flip", "mobius_qsa", "forgetting_indexer"):
            self.gate_proj = nn.Linear(config.d_model, 1, bias=True)
            nn.init.zeros_(self.gate_proj.weight)
            nn.init.constant_(self.gate_proj.bias, config.gate_init_bias)
        if self.variant == "mobius_qsa":
            self.slot_proj = nn.Linear(config.d_model, self.num_slots, bias=False)

    def _compute_modulation(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return (cumulative_phase [B, T, num_slots], cumulative_forgetting [B, T])."""
        if self.variant == "baseline":
            return None, None
        gate_z = self.gate_proj(x).squeeze(-1)  # [B, T]
        if self.variant == "global_flip":
            delta = math.pi * torch.sigmoid(gate_z)  # [B, T]
            phi = torch.cumsum(delta, dim=-1).unsqueeze(-1).expand(-1, -1, self.num_slots)
            return phi, None
        if self.variant == "mobius_qsa":
            delta = math.pi * torch.sigmoid(gate_z).unsqueeze(-1)  # [B, T, 1]
            slot_w = F.softmax(self.slot_proj(x), dim=-1)  # [B, T, S]
            phi = torch.cumsum(delta * slot_w, dim=1)
            return phi, None
        # Plan B: forgetting_indexer
        alpha = torch.sigmoid(gate_z)
        log_retain = torch.log(torch.clamp(1.0 - alpha, min=1e-6))
        cum_f = torch.cumsum(log_retain, dim=-1)  # [B, T] <= 0
        return None, cum_f

    def _apply_polarity_phase(self, t: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """Apply contextual phase rotation only to the last `2 * num_slots` polarity dims."""
        pol_dims = 2 * self.num_slots
        prefix = t[..., :-pol_dims]
        pol = t[..., -pol_dims:]
        cos = torch.cos(phi).unsqueeze(1)  # [B, 1, T, S]
        sin = torch.sin(phi).unsqueeze(1)
        rot_pol = _apply_rotary_2d(pol, cos, sin)
        return torch.cat((prefix, rot_pol), dim=-1)

    def _run_indexer(
        self,
        x: torch.Tensor,
        phi: torch.Tensor | None,
        cum_f: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute causal block-4 Top-k token mask [B, T, T] and last-token selected block IDs."""
        bsz, seq_len, _ = x.shape
        device = x.device
        num_full_blocks = seq_len // self.block_size

        # If context fits entirely inside the Top-k block budget, use full causal mask
        causal = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
        if num_full_blocks <= self.topk_blocks or num_full_blocks == 0:
            all_blocks = torch.arange(max(1, num_full_blocks), device=device)
            return causal.unsqueeze(0).expand(bsz, -1, -1), all_blocks.unsqueeze(0).expand(bsz, -1)

        idx_q = self.idx_q_proj(x).view(bsz, seq_len, self.indexer_heads, self.indexer_dim)
        idx_q = idx_q.transpose(1, 2)  # [B, H_idx, T, D_idx]
        idx_k = self.idx_k_norm(self.idx_k_proj(x)).unsqueeze(1)  # [B, 1, T, D_idx]

        if phi is not None:
            idx_q = self._apply_polarity_phase(idx_q, phi)
            idx_k = self._apply_polarity_phase(idx_k, phi)

        # Compress keys in blocks of `block_size` (4 tokens) by mean pooling
        trim = num_full_blocks * self.block_size
        blk_k = idx_k[:, :, :trim, :].view(
            bsz, 1, num_full_blocks, self.block_size, self.indexer_dim
        )
        blk_k = blk_k.mean(dim=3)  # [B, 1, N_blk, D_idx]

        # MQA score averaged over the 4 indexer query heads
        scores = torch.matmul(idx_q, blk_k.transpose(-2, -1)) / math.sqrt(self.indexer_dim)
        scores = scores.mean(dim=1)  # [B, T, N_blk]

        if cum_f is not None:
            blk_f = cum_f[:, :trim].view(bsz, num_full_blocks, self.block_size).mean(dim=-1)
            scores = scores + (cum_f.unsqueeze(-1) - blk_f.unsqueeze(1))

        # Causal block visibility: block b ends at (b+1)*block_size - 1
        q_pos = torch.arange(seq_len, device=device).unsqueeze(1)
        blk_end = (torch.arange(num_full_blocks, device=device) + 1) * self.block_size - 1
        blk_causal = q_pos >= blk_end.unsqueeze(0)
        scores = scores.masked_fill(~blk_causal.unsqueeze(0), -1e9)

        k_sel = min(self.topk_blocks, num_full_blocks)
        topk_idx = torch.topk(scores, k=k_sel, dim=-1).indices  # [B, T, k_sel]

        # Scatter selected blocks into token mask
        blk_mask = torch.zeros((bsz, seq_len, num_full_blocks), device=device, dtype=torch.bool)
        blk_mask.scatter_(2, topk_idx, True)
        tok_mask_trim = blk_mask.repeat_interleave(self.block_size, dim=2)
        if trim < seq_len:
            tail = torch.ones((bsz, seq_len, seq_len - trim), device=device, dtype=torch.bool)
            tok_mask = torch.cat((tok_mask_trim, tail), dim=2)
        else:
            tok_mask = tok_mask_trim

        # Always keep current token + causal constraint
        eye = torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0)
        tok_mask = (tok_mask | eye) & causal.unsqueeze(0)
        return tok_mask, topk_idx[:, -1, :]

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_indexer_blocks: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, _ = x.shape
        phi, cum_f = self._compute_modulation(x)
        tok_mask, last_selected_blocks = self._run_indexer(x, phi, cum_f)

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        cos, sin = _standard_rope_cos_sin(seq_len, self.head_dim, x.device, q.dtype)
        q = _apply_rotary_2d(q, cos, sin)
        k = _apply_rotary_2d(k, cos, sin)

        if phi is not None:
            q = self._apply_polarity_phase(q, phi)
            k = self._apply_polarity_phase(k, phi)

        if self.kv_group_size > 1:
            k = k.repeat_interleave(self.kv_group_size, dim=1)
            v = v.repeat_interleave(self.kv_group_size, dim=1)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if cum_f is not None:
            rel_f = cum_f.unsqueeze(2) - cum_f.unsqueeze(1)  # [B, T, T] <= 0 on lower triangle
            attn_logits = attn_logits + rel_f.unsqueeze(1)

        attn_logits = attn_logits.masked_fill(~tok_mask.unsqueeze(1), -1e9)
        attn_weights = F.softmax(attn_logits, dim=-1)
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out), (last_selected_blocks if return_indexer_blocks else None)


class HybridBlock(nn.Module):
    """Single transformer layer (either GatedDeltaNet or QSA) + SwiGLU FFN."""

    def __init__(self, config: HybridConfig, *, is_qsa: bool) -> None:
        super().__init__()
        self.is_qsa = is_qsa
        self.norm1 = RMSNorm(config.d_model)
        self.mixer: nn.Module = (
            QwenSparseAttentionLayer(config) if is_qsa else GatedDeltaNetLayer(config)
        )
        self.norm2 = RMSNorm(config.d_model)
        self.mlp = SwiGLU(config.d_model)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_indexer_blocks: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.norm1(x)
        if self.is_qsa:
            mixed, blk_ids = self.mixer(h, return_indexer_blocks=return_indexer_blocks)
        else:
            mixed = self.mixer(h)
            blk_ids = None
        x = x + mixed
        x = x + self.mlp(self.norm2(x))
        return x, blk_ids


class MobiusQSAHybridLM(nn.Module):
    """3:1 Gated DeltaNet + QSA Hybrid Causal Language Model for controlled ablations."""

    def __init__(self, config: HybridConfig, vocab_size: int) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, config.d_model)

        layers: list[HybridBlock] = []
        for _ in range(config.num_blocks):
            for _ in range(config.linear_layers_per_block):
                layers.append(HybridBlock(config, is_qsa=False))
            for _ in range(config.sparse_layers_per_block):
                layers.append(HybridBlock(config, is_qsa=True))
        self.layers = nn.ModuleList(layers)
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        return_indexer_blocks: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.embed(input_ids)
        qsa_selected: list[torch.Tensor] = []
        for layer in self.layers:
            x, blk_ids = layer(x, return_indexer_blocks=return_indexer_blocks)
            if blk_ids is not None:
                qsa_selected.append(blk_ids)
        logits = self.lm_head(self.final_norm(x))
        return logits, qsa_selected


def run_torch_physics_preflight(vocab_size: int = 128) -> dict[str, Any]:
    """Run CPU physics checks on all 4 variants: shapes, causality, finite grads."""
    torch.manual_seed(0)
    results: dict[str, Any] = {}
    for variant in ("baseline", "global_flip", "mobius_qsa", "forgetting_indexer"):
        cfg = HybridConfig(
            variant=variant,
            num_blocks=1,
            linear_layers_per_block=3,
            sparse_layers_per_block=1,
            d_model=64,
            num_heads=4,
            num_kv_heads=2,
            head_dim=16,
            qsa_block_size=4,
            qsa_topk_blocks=4,
            num_topic_slots=4,
        )
        model = MobiusQSAHybridLM(cfg, vocab_size=vocab_size)
        ids = torch.randint(1, vocab_size, (2, 24))
        logits, qsa_blks = model(ids, return_indexer_blocks=True)
        assert logits.shape == (2, 24, vocab_size)
        assert len(qsa_blks) == 1

        # Causality check: perturbing the last token must not change logits at earlier positions
        ids_mod = ids.clone()
        ids_mod[:, -1] = (ids_mod[:, -1] + 1) % (vocab_size - 1) + 1
        logits_mod, _ = model(ids_mod)
        max_causal_diff = (logits[:, :-1, :] - logits_mod[:, :-1, :]).abs().max().item()
        assert max_causal_diff < 1e-5, f"Causal leakage in {variant}: {max_causal_diff}"

        # Gradient flow check
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, vocab_size), ids[:, 1:].reshape(-1))
        loss.backward()
        grad_ok = all(
            p.grad is not None and torch.isfinite(p.grad).all().item()
            for p in model.parameters()
            if p.requires_grad
        )
        assert grad_ok, f"Non-finite or missing gradients in {variant}"

        results[variant] = {
            "params": model.count_parameters(),
            "max_causal_diff": round(max_causal_diff, 8),
            "loss": round(float(loss.item()), 4),
        }
    return results
