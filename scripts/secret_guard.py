#!/usr/bin/env python3
"""Zero-trust secret & credential scanner for Mobius-QSA."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_FILENAMES = {
    "kaggle.json",
    "access_token",
    "access_token_cache.json",
    ".env",
    "session.key",
}

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Kaggle API token", re.compile(r"KGAT_[A-Za-z0-9]{16,}")),
    ("GitHub classic/OAuth token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("GitHub fine-grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("Private key PEM header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]


def iter_tracked_or_workspace_files(root: Path) -> list[Path]:
    """Return git-tracked files when in a repo, otherwise walk the workspace."""
    try:
        out = subprocess.check_output(
            ["git", "ls-files", "-z"],
            cwd=root,
            stderr=subprocess.DEVNULL,
        )
        paths = [root / p for p in out.decode("utf-8").split("\x00") if p]
        if paths:
            return [p for p in paths if p.is_file()]
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    ignored = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".kaggle_build", ".venv"}
    files: list[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and not any(part in ignored for part in path.parts):
            files.append(path)
    return files


def scan_paths(paths: list[Path], root: Path) -> list[str]:
    """Scan files for forbidden names and secret token patterns."""
    findings: list[str] = []
    for path in paths:
        rel = path.relative_to(root).as_posix()
        if path.name in FORBIDDEN_FILENAMES:
            findings.append(f"[FORBIDDEN_FILE] {rel}")
            continue
        if rel == "scripts/secret_guard.py" or rel.startswith("tests/"):
            # Skip regex definitions and synthetic unit-test fixtures
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            findings.append(f"[READ_ERROR] {rel}: {exc}")
            continue
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(text):
                findings.append(f"[SECRET_MATCH] {label} detected in {rel}")
    return findings


def main() -> int:
    paths = iter_tracked_or_workspace_files(ROOT)
    findings = scan_paths(paths, ROOT)
    if findings:
        print("Secret Guard FAILED:", file=sys.stderr)
        for item in findings:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"Secret Guard OK ({len(paths)} files scanned).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
