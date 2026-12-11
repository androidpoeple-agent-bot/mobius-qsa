# Architecture Overview

`mobius-qsa` separates **control-plane verification** (local sandbox + GitHub Actions CPU) from **compute-plane execution** (asynchronous Kaggle GPUs).

## Two-Plane Execution Model

1. **Zero-Trust Control Plane (GitHub + Local)**
   - Enforces SHA-pinned Actions, zero secret leaks (`scripts/secret_guard.py`), and immutable evaluation/gate boundaries (`scripts/check_anti_tamper.py`).
   - Validates every experiment result JSON in `results/ledger/` via `scripts/verify_ledger.py` before any number is cited in docs.
   - Runs fast CPU pre-flight tests (`pytest`) for determinism, causal isolation, and zero-init equivalence before spending GPU quota.

2. **Async GPU Compute Plane (Kaggle CLI)**
   - `scripts/kaggle_dispatch.py` reads an `experiments/*.yaml` spec, stamps the current git `commit_sha` and `config_hash` into `dispatch_manifest.json`, and builds/pushes a self-contained Kaggle Kernel bundle.
   - Completed runs return a structured `run_summary.json` stored in `results/ledger/`.

## Research Scope Alignment (Qwen4 3:1 Hybrid)

- **75% Gated DeltaNet layers**: Fixed-size state recurrence (natively handles Householder-style overwriting).
- **25% QSA / DSA sparse-attention layers**: Lightweight block Indexer selects Top-$k$ blocks over static KV cache.
- **Target Hypothesis**: Stale or explicitly negated premises poison Top-$k$ Indexer selection; slotted cumulative phase modulation (`mobius_qsa`) or $O(1)$ scalar suppression (`forgetting_indexer`) on the sparse layers/Indexer removes retrieval poisoning without breaking FlashAttention or static KV caches.
