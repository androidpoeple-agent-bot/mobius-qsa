# Architectural Decision Records (ADR)

## ADR-001: Target QSA/DSA Indexer Poisoning on 3:1 Hybrid Models (2026-12-11)

- **Context**: `Qwen4-35B-A3B` uses a 3:1 hybrid of Gated DeltaNet (30 layers) and Qwen Sparse Attention (10 layers, block-4 Indexer selecting Top-512 blocks).
- **Decision**: Refocus Möbius-Attention experiments from dense-only RoPE onto the **sparse-attention layers and their Indexer**, comparing slotted cumulative phase (`mobius_qsa`) and $O(1)$ scalar suppression (`forgetting_indexer`) against `baseline` and rank-1 `global_flip`.
- **Consequence**: Directly addresses 2026 sparse-attention bottlenecks instead of duplicating what Gated DeltaNet already solves.

## ADR-002: Extract Zero-Trust Kernel & Adapt for Async Kaggle ML Research (2026-12-11)

- **Context**: Qedium's web/WASM engineering harness (`pnpm`, Cloudflare Pages, browser E2E) does not map to remote GPU ML research, yet its zero-trust invariants (SHA pinning, secret scanning, anti-tamper, SSOT truth verification) directly prevent scientific drift.
- **Decision**: Retain the zero-trust supply-chain and anti-tamper kernel, replace web doc checks with `verify_ledger.py` (Artifact-to-Doc SSOT) and CPU pre-flight physics tests, and keep `experiments/` flexible.
- **Consequence**: Zero unverified metrics in docs, zero token leaks, and fast iteration on Kaggle GPUs.

## ADR-003: Three-Phase Decoupled Experimental Design (2026-12-11)

- **Context**: Offloading 35B MoE experts to SSD/RAM works for 4-bit inference diagnosis on Kaggle GPUs, but full backprop over 256 routed experts is I/O-bound and confounds architectural effects.
- **Decision**: Decouple into (1) inference-only QSA Indexer diagnosis on `Qwen4-35B-A3B`, (2) from-scratch controlled 3:1 hybrid ablation at 50M–150M scale, and (3) optional frozen-backbone offline Indexer gate adaptation.
- **Consequence**: Clean causal attribution and realistic compute budgets.
