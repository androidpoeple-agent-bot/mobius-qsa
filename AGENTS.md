# AGENTS.md — Mobius-QSA Research Engineering Contract

This repository adapts a **zero-trust control plane** for ML architecture research (Möbius-Attention & sparse-attention premise erasure on Qwen4-style 3:1 Gated DeltaNet + QSA/DSA hybrid models), paired with **asynchronous Kaggle GPU execution**.

## 1. Subsystem Map

1. **`eval/` (Immutable Truth Harness)**: Deterministic counterfactual premise-negation & variable flip-flop benchmark generators and metrics. Protected by `anti-tamper`.
2. **`src/mobius_qsa/` (Model & Probe Core)**: Pluggable architecture variants (`baseline`, `global_flip`, `mobius_qsa`, `forgetting_indexer`) and Qwen4-35B-A3B QSA Indexer diagnostic probes.
3. **`scripts/` (Control Plane & Gates)**: `secret_guard.py`, `check_anti_tamper.py`, `verify_ledger.py`, and `kaggle_dispatch.py`.
4. **`experiments/` & `results/ledger/` (Exploration & Verified Ledger)**: Declarative YAML configs (high freedom) and structured JSON run summaries bound to exact git commit SHAs (SSOT).

## 2. Hard Red Lines (Never Weaken)

- **Zero Secrets in Git**: Never commit `KGAT_*`, `kaggle.json`, `.env`, or tokens. Always pass `scripts/secret_guard.py`.
- **Zero-Trust Workflows**: Every GitHub Action must be pinned to a full 40-char commit SHA with `persist-credentials: false` and minimal `permissions: contents: read`.
- **Immutable Eval on Model PRs**: Never silently edit `eval/` or gate scripts inside a model/experiment PR to make numbers look better. Benchmark changes require an explicit `eval-change` commit/PR with ADR rationale in `docs/DECISIONS.md`.
- **No Unverified Numbers**: Metrics cited in `README.md` or papers must trace to a verified `results/ledger/*.json` artifact with a real `commit_sha` and `seed`.
- **No Large Binaries in Git**: Weights, checkpoints, and raw caches stay on Kaggle Datasets / HF Hub / local `/tmp`.

## 3. Calibrated Rigidity

- Keep `eval/`, `scripts/`, and `.github/workflows/` strict and deterministic.
- Keep `experiments/` nimble—no artificial line-count limits or stylistic micromanagement on exploratory configs or notebooks.
- Run the local preflight gate before every push:
  ```bash
  python3 scripts/secret_guard.py
  python3 scripts/check_anti_tamper.py
  python3 scripts/verify_ledger.py
  ruff check . && ruff format --check . && pytest
  ```
- Architectural rationale lives in `docs/DECISIONS.md`.
