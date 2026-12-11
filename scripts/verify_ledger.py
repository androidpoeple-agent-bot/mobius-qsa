#!/usr/bin/env python3
"""Experiment Ledger SSOT verifier for Mobius-QSA."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER_DIR = ROOT / "results" / "ledger"

REQUIRED_KEYS = {
    "run_id": str,
    "phase": str,
    "variant": str,
    "commit_sha": str,
    "seed": int,
    "hardware": str,
    "config_hash": str,
    "metrics": dict,
    "timestamp_utc": str,
}

HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
LEDGER_REF_RE = re.compile(r"results/ledger/([A-Za-z0-9._-]+\.json)")


def verify_ledger_file(path: Path) -> list[str]:
    """Validate a single ledger JSON entry against the strict scientific schema."""
    errors: list[str] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{path.name}: invalid JSON ({exc})"]

    if not isinstance(data, dict):
        return [f"{path.name}: top-level JSON must be an object"]

    for key, expected_type in REQUIRED_KEYS.items():
        if key not in data:
            errors.append(f"{path.name}: missing required key '{key}'")
            continue
        if not isinstance(data[key], expected_type):
            errors.append(
                f"{path.name}: key '{key}' must be {expected_type.__name__}, "
                f"got {type(data[key]).__name__}"
            )

    sha = data.get("commit_sha", "")
    if isinstance(sha, str) and not HEX_SHA_RE.match(sha):
        errors.append(f"{path.name}: commit_sha '{sha}' is not a valid git hex SHA")

    metrics = data.get("metrics")
    if isinstance(metrics, dict) and not metrics:
        errors.append(f"{path.name}: metrics object must not be empty")

    return errors


def verify_doc_references(root: Path, ledger_dir: Path) -> list[str]:
    """Ensure any ledger JSON file referenced in README/docs actually exists."""
    errors: list[str] = []
    doc_files = [root / "README.md", *sorted((root / "docs").glob("*.md"))]
    for doc in doc_files:
        if not doc.is_file():
            continue
        text = doc.read_text(encoding="utf-8")
        for ref in LEDGER_REF_RE.findall(text):
            if not (ledger_dir / ref).is_file():
                errors.append(
                    f"{doc.relative_to(root).as_posix()}: broken ledger reference "
                    f"'results/ledger/{ref}'"
                )
    return errors


def main() -> int:
    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    ledger_files = sorted(LEDGER_DIR.glob("*.json"))
    errors: list[str] = []
    for lf in ledger_files:
        errors.extend(verify_ledger_file(lf))
    errors.extend(verify_doc_references(ROOT, LEDGER_DIR))

    if errors:
        print("Ledger SSOT Verification FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"Ledger SSOT OK ({len(ledger_files)} ledger entries verified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
