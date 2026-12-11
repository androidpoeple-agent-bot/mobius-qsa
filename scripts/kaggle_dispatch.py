#!/usr/bin/env python3
"""Asynchronous Kaggle GPU dispatcher and ledger collector for Mobius-QSA."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / ".kaggle_build"
LEDGER_DIR = ROOT / "results" / "ledger"
DEFAULT_REPO_URL = "https://github.com/androidpoeple-agent-bot/mobius-qsa.git"


def current_git_sha(root: Path) -> str:
    """Return current HEAD commit SHA, or '0000000' outside a git repository."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "0000000"


def config_sha256(config_path: Path) -> str:
    """Compute stable SHA-256 digest of an experiment YAML config."""
    return hashlib.sha256(config_path.read_bytes()).hexdigest()[:16]


def load_experiment_config(config_path: Path) -> dict[str, Any]:
    """Load and minimally validate an experiment YAML configuration."""
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Experiment config must be a YAML mapping: {config_path}")
    for required in ("run_id", "phase", "kaggle_slug", "title", "entrypoint"):
        if required not in data:
            raise ValueError(f"Missing required field '{required}' in {config_path}")
    return data


def build_kernel_bundle(config_path: Path, output_dir: Path) -> Path:
    """Generate Kaggle kernel-metadata.json and runner script bound to git commit SHA."""
    cfg = load_experiment_config(config_path)
    sha = current_git_sha(ROOT)
    cfg_hash = config_sha256(config_path)

    bundle_dir = output_dir / str(cfg["run_id"])
    bundle_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "id": cfg["kaggle_slug"],
        "title": cfg["title"],
        "code_file": "run_kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": bool(cfg.get("is_private", True)),
        "enable_gpu": bool(cfg.get("enable_gpu", True)),
        "machine_shape": str(cfg.get("machine_shape", "NvidiaTeslaT4")),
        "enable_tpu": bool(cfg.get("enable_tpu", False)),
        "enable_internet": bool(cfg.get("enable_internet", True)),
        "dataset_sources": list(cfg.get("dataset_sources", [])),
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": list(cfg.get("model_sources", [])),
    }
    (bundle_dir / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "run_id": cfg["run_id"],
        "phase": cfg["phase"],
        "variant": cfg.get("variant", "diagnostic"),
        "commit_sha": sha,
        "config_hash": cfg_hash,
        "seed": int(cfg.get("seed", 42)),
        "entrypoint": cfg["entrypoint"],
        "repo_url": str(cfg.get("repo_url", DEFAULT_REPO_URL)),
        "params": cfg.get("params", {}),
    }
    (bundle_dir / "dispatch_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    runner_code = f'''"""Auto-generated Kaggle GPU runner bound to commit {sha}."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

MANIFEST = json.loads({json.dumps(json.dumps(manifest, ensure_ascii=False))})


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"$ {{' '.join(cmd)}}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def main() -> int:
    work_root = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    manifest_path = work_root / "dispatch_manifest.json"
    manifest_path.write_text(
        json.dumps(MANIFEST, indent=2, ensure_ascii=False) + "\\n",
        encoding="utf-8",
    )

    repo_dir = Path("/tmp/mobius-qsa-repo")
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    run(["git", "clone", MANIFEST["repo_url"], str(repo_dir)])
    run(["git", "checkout", MANIFEST["commit_sha"]], cwd=repo_dir)

    run([sys.executable, "-m", "pip", "install", "--quiet", "huggingface_hub", "pyyaml"])

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{{repo_dir / 'src'}}:{{repo_dir}}"
    run(
        [
            sys.executable,
            "-m",
            MANIFEST["entrypoint"],
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(work_root),
        ],
        cwd=repo_dir,
        env=env,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
    (bundle_dir / "run_kernel.py").write_text(runner_code, encoding="utf-8")
    return bundle_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dispatch Mobius-QSA experiments to Kaggle GPU.")
    parser.add_argument("--config", type=Path, required=True, help="Path to experiment YAML file")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build Kaggle bundle locally without pushing to Kaggle",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Push generated bundle to Kaggle via `kaggle kernels push`",
    )
    args = parser.parse_args(argv)

    bundle_dir = build_kernel_bundle(args.config.resolve(), BUILD_DIR)
    print(f"Built Kaggle kernel bundle at: {bundle_dir}")

    if args.push and not args.dry_run:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(bundle_dir)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
