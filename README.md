# Mobius-QSA

Zero-trust research harness for investigating **sparse-attention premise erasure** and **Möbius-Attention** (cumulative contextual phase reversal vs. $O(1)$ forgetting bias) on **Qwen4-style hybrid architectures** (3:1 Gated DeltaNet + Qwen/DeepSeek Sparse Attention).

## Research Direction

Modern long-context hybrid LLMs such as `Qwen4-35B-A3B` combine recurrent linear-attention layers (`Gated DeltaNet`, 75% of layers) with sparse-attention layers (`QSA` / `DSA`, 25% of layers) guided by a lightweight Top-$k$ Indexer. While Gated DeltaNet natively overwrites state via Householder-like updates, sparse-attention layers and their Indexers still rely on non-negative scores over static KV blocks—creating **Indexer Retrieval Poisoning** when superseded or negated premises stay lexically similar to the query.

This repository executes a strictly decoupled three-phase experimental protocol:

1. **Phase 1 — Live Diagnosis on `Qwen4-35B-A3B` (Inference-Only)**: Measure QSA Indexer stale-premise intrusion rates and oracle suppression gains on long-context counterfactual premise-negation tasks.
2. **Phase 2 — Controlled 3:1 Hybrid Ablation (From Scratch)**: Compare `baseline`, `global_flip` (rank-1 control), `mobius_qsa` (slotted cumulative phase), and `forgetting_indexer` ($O(1)$ scalar suppression) under matched parameters, QK-Norm, and seeds on Kaggle GPUs.
3. **Phase 3 — Plug-in Indexer Adaptation (Optional)**: Freeze the 35B MoE backbone and train only lightweight QSA Indexer gates offline from cached layer inputs.

## Zero-Trust Control Plane

- **Pinned CI Supply Chain**: Full 40-char SHA pinning, `persist-credentials: false`, `permissions: contents: read`.
- **Pre-Flight CPU Physics Gate**: Secret guard, anti-tamper guard over `eval/` & gates, ledger SSOT verifier, Ruff, and Pytest.
- **Async Kaggle GPU Ledger**: Every remote GPU run is dispatched from a git commit and recorded as a verified JSON entry in `results/ledger/`.

## Quick Verification

```bash
python3 scripts/secret_guard.py
python3 scripts/check_anti_tamper.py
python3 scripts/verify_ledger.py
ruff check . && ruff format --check . && pytest
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DECISIONS.md](docs/DECISIONS.md) for details.
