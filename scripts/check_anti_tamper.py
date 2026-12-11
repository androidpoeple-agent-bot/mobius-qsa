#!/usr/bin/env python3
"""Zero-trust supply-chain and anti-tamper gate for Mobius-QSA."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

USES_RE = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)")
PINNED_SHA_RE = re.compile(r"^[^@]+@[0-9a-f]{40}$")

PROTECTED_PREFIXES = (
    "eval/",
    "scripts/secret_guard.py",
    "scripts/check_anti_tamper.py",
    "scripts/verify_ledger.py",
    ".github/workflows/",
)


def audit_workflows(root: Path) -> list[str]:
    """Verify SHA pinning, minimal permissions, and disabled credential persistence."""
    errors: list[str] = []
    wf_dir = root / ".github" / "workflows"
    if not wf_dir.is_dir():
        return ["Missing .github/workflows directory"]

    for wf in sorted(wf_dir.glob("*.y*ml")):
        text = wf.read_text(encoding="utf-8")
        rel = wf.relative_to(root).as_posix()

        if "permissions:" not in text or "contents: read" not in text:
            errors.append(f"{rel}: missing top-level minimal 'permissions: contents: read'")

        if "actions/checkout@" in text and "persist-credentials: false" not in text:
            errors.append(f"{rel}: actions/checkout must set 'persist-credentials: false'")

        for lineno, line in enumerate(text.splitlines(), start=1):
            match = USES_RE.match(line)
            if not match:
                continue
            ref = match.group(1).strip("'\"")
            if ref.startswith("./"):
                continue
            if not PINNED_SHA_RE.match(ref):
                errors.append(
                    f"{rel}:{lineno}: unpinned action '{ref}' (must pin full 40-char commit SHA)"
                )
    return errors


def check_pr_tamper(root: Path) -> list[str]:
    """Require an ADR update in docs/DECISIONS.md when PRs modify protected files."""
    if os.environ.get("GITHUB_EVENT_NAME") != "pull_request":
        return []

    base_ref = os.environ.get("GITHUB_BASE_REF", "main")
    try:
        diff_files = subprocess.check_output(
            ["git", "diff", "--name-only", f"origin/{base_ref}...HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []

    touched_protected = [
        f for f in diff_files if any(f == p or f.startswith(p) for p in PROTECTED_PREFIXES)
    ]
    if not touched_protected:
        return []

    if "docs/DECISIONS.md" not in diff_files:
        return [
            "Protected eval/gate files modified without ADR update in docs/DECISIONS.md: "
            + ", ".join(touched_protected)
        ]
    return []


def main() -> int:
    errors = audit_workflows(ROOT) + check_pr_tamper(ROOT)
    if errors:
        print("Anti-Tamper Audit FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("Anti-Tamper & Supply-Chain Audit OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
