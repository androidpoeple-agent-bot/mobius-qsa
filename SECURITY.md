# Security Policy

## Reporting a Vulnerability or Credential Leak

If you discover a security issue, workflow permission flaw, or accidental credential exposure in this repository, please report it privately via GitHub Security Advisories or email `androidpeople-ageent-bot@proton.me`.

## Repository Security Baselines

- **Zero Secrets in Git**: API tokens (`KGAT_*`, `kaggle.json`, `gho_*`, `ghp_*`, `hf_*`) must never be committed. `scripts/secret_guard.py` runs on every push and pull request.
- **Pinned Supply Chain**: All third-party GitHub Actions are pinned to full 40-character commit SHAs with top-level `permissions: contents: read` and `persist-credentials: false`.
- **Immutable Evaluation Harness**: `eval/` and security/ledger gate scripts are protected by `scripts/check_anti_tamper.py`.
