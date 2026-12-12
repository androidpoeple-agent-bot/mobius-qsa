"""Phase 1 Diagnostic Probe: Qwen4-35B-A3B QSA Indexer Poisoning & Oracle Suppression.

Supports two execution backends:
1. `proxy_qsa`: Deterministic local CPU white-box QSA block-4 Indexer probe for
   instant physics & pipeline verification (zero GPU / external download needed).
2. `llama_cpp_gguf`: Real `Qwen4-35B-A3B` inference on Kaggle GPU (T4x2 or P100)
   using llama.cpp with `-ot per_layer_token_embd=CPU` Engram RAM offload,
   evaluating paired `raw` vs `oracle_erased` prompts across `dense_short`
   (< 2,048 tokens) and `sparse_long` (> 2,048 tokens, QSA Top-512 active) regimes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.adversarial_qsa_stress import generate_adversarial_qsa_stress_dataset
from eval.cascading_saturation_stress import (
    generate_cascading_false_premise_dataset,
    generate_state_saturation_dataset,
)
from eval.metrics import EvalSummary, compute_eval_summary, compute_indexer_poison_rate
from eval.premise_negation import PremiseSample, generate_premise_negation_dataset

DEFAULT_LLAMA_RELEASE = "b13171"
DEFAULT_GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"

# Exact verified shard paths from HuggingFace Hub (unsloth/Qwen4-35B-A3B-GGUF)
GGUF_QUANT_SHARDS: dict[str, tuple[str, str]] = {
    "UD-IQ2_XXS": (
        "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
    ),
    "UD-IQ3_XXS": (
        "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
        "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
    ),
    "UD-IQ4_XS": (
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
    ),
}


def oracle_redact_stale_spans(sample: PremiseSample) -> str:
    """Replace stale premise spans with neutral filler while preserving active spans."""
    stale_spans = sorted(
        (sp for sp in sample.spans if sp.is_stale),
        key=lambda sp: sp.start_char,
    )
    if not stale_spans:
        return sample.prompt

    out: list[str] = []
    cursor = 0
    for idx, sp in enumerate(stale_spans, start=1):
        if sp.start_char < cursor:
            continue
        out.append(sample.prompt[cursor : sp.start_char])
        out.append(f"Log entry R{idx}: retracted historical record purged by oracle gate.\n")
        cursor = sp.end_char
    out.append(sample.prompt[cursor:])
    return "".join(out)


def align_stale_blocks(
    sample: PremiseSample,
    token_offsets: list[tuple[int, int]],
    block_size: int = 4,
) -> set[int]:
    """Map character-level stale premise spans to QSA block IDs (block_size=4)."""
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    stale_spans = [sp for sp in sample.spans if sp.is_stale]
    stale_blocks: set[int] = set()
    for tok_idx, (t_start, t_end) in enumerate(token_offsets):
        for sp in stale_spans:
            if t_start < sp.end_char and t_end > sp.start_char:
                stale_blocks.add(tok_idx // block_size)
                break
    return stale_blocks


def _simple_word_offsets(text: str) -> list[tuple[int, int]]:
    """Deterministic whitespace/punctuation tokenizer returning (start, end) char offsets."""
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _token_hash_vec(token: str, dim: int = 16) -> list[float]:
    """Deterministic unit-norm pseudo-embedding for local CPU QSA Indexer simulation."""
    digest = hashlib.sha256(token.lower().encode("utf-8")).digest()
    raw = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [x / norm for x in raw]


def run_proxy_qsa_probe(
    *,
    seed: int = 42,
    num_samples: int = 16,
    num_variables: int = 4,
    num_flips: int = 2,
    distractors_per_step: int = 24,
    block_size: int = 4,
    top_k_blocks: int = 16,
) -> dict[str, Any]:
    """Run deterministic white-box block-4 QSA Indexer poisoning simulation on CPU."""
    samples = generate_premise_negation_dataset(
        num_samples=num_samples,
        seed=seed,
        num_variables=num_variables,
        num_flips=num_flips,
        distractors_per_step=distractors_per_step,
    )

    raw_poison_rates: list[float] = []
    oracle_poison_rates: list[float] = []
    raw_preds: list[str] = []
    oracle_preds: list[str] = []

    for sample in samples:
        offsets = _simple_word_offsets(sample.prompt)
        tokens = [sample.prompt[s:e] for s, e in offsets]
        stale_blocks = align_stale_blocks(sample, offsets, block_size=block_size)

        # Build block-4 mean-pooled keys (mirrors Qwen4 QSA compress_ratio=4)
        num_blocks = len(tokens) // block_size
        query_vec = _token_hash_vec(sample.target_variable)
        scores: list[tuple[float, int]] = []
        for blk_id in range(num_blocks):
            blk_tokens = tokens[blk_id * block_size : (blk_id + 1) * block_size]
            vecs = [_token_hash_vec(t) for t in blk_tokens]
            mean_key = [sum(v[d] for v in vecs) / block_size for d in range(len(query_vec))]
            dot = sum(q * k for q, k in zip(query_vec, mean_key, strict=True))
            scores.append((dot, blk_id))

        scores.sort(key=lambda item: item[0], reverse=True)
        selected_raw = [blk_id for _, blk_id in scores[:top_k_blocks]]
        selected_oracle = [blk_id for _, blk_id in scores if blk_id not in stale_blocks][
            :top_k_blocks
        ]

        raw_rate = compute_indexer_poison_rate(selected_raw, stale_blocks)
        oracle_rate = compute_indexer_poison_rate(selected_oracle, stale_blocks)
        raw_poison_rates.append(raw_rate)
        oracle_poison_rates.append(oracle_rate)

        # Simulated downstream readout: if stale blocks dominate top-k, predict stale value
        raw_preds.append(sample.stale_answers[0] if raw_rate > 0.0 else sample.expected_answer)
        oracle_preds.append(sample.expected_answer)

    raw_summary = compute_eval_summary(
        raw_preds,
        [s.expected_answer for s in samples],
        [s.stale_answers for s in samples],
    )
    oracle_summary = compute_eval_summary(
        oracle_preds,
        [s.expected_answer for s in samples],
        [s.stale_answers for s in samples],
    )

    return {
        "backend": "proxy_qsa",
        "num_samples": num_samples,
        "block_size": block_size,
        "top_k_blocks": top_k_blocks,
        "raw_indexer_poison_rate": round(sum(raw_poison_rates) / len(raw_poison_rates), 4),
        "oracle_indexer_poison_rate": round(sum(oracle_poison_rates) / len(oracle_poison_rates), 4),
        "raw_exact_match_rate": round(raw_summary.exact_match_rate, 4),
        "raw_stale_poison_rate": round(raw_summary.stale_poison_rate, 4),
        "oracle_exact_match_rate": round(oracle_summary.exact_match_rate, 4),
        "oracle_stale_poison_rate": round(oracle_summary.stale_poison_rate, 4),
        "oracle_em_gain": round(oracle_summary.exact_match_rate - raw_summary.exact_match_rate, 4),
    }


def detect_gpu_hardware() -> tuple[str, float]:
    """Return (hardware_description, total_vram_gib) via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if not lines:
            return "CPU", 0.0
        names: list[str] = []
        total_mib = 0.0
        for ln in lines:
            parts = [p.strip() for p in ln.split(",")]
            names.append(parts[0])
            total_mib += float(parts[1])
        desc = f"{len(names)}x {names[0]} ({total_mib / 1024.0:.1f} GiB VRAM)"
        return desc, total_mib / 1024.0
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return "CPU", 0.0


def select_gguf_quant(total_vram_gib: float, override: str | None = None) -> str:
    """Choose the highest-quality Qwen4-35B-A3B GGUF quant that safely fits GPU VRAM."""
    if override and override in GGUF_QUANT_SHARDS:
        return override
    if total_vram_gib >= 24.0:
        return "UD-IQ4_XS"
    return "UD-IQ2_XXS"


def _download_and_extract_tar_gz(url: str, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / Path(url).name
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mobius-QSA-Research/0.1"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp, archive.open("wb") as out:
        shutil.copyfileobj(resp, out)
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(dest_dir)
    archive.unlink(missing_ok=True)


def _has_cuda_device_output(output: str) -> bool:
    """Return True if `llama-server --list-devices` reports at least one CUDA device."""
    return bool(re.search(r"\bCUDA\d+\b", output))


def _collect_so_dirs(root: Path) -> str:
    """Collect all directories under `root` containing shared libraries for LD_LIBRARY_PATH."""
    dirs = {str(p.parent) for p in root.rglob("*.so*")}
    dirs.add(str(root))
    return ":".join(sorted(dirs))


def _check_cuda_devices(server_bin: Path, lib_path: str) -> bool:
    """Probe llama-server --list-devices and log detected accelerator backends."""
    env = os.environ.copy()
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lib_path}:{existing_ld}" if existing_ld else lib_path
    proc = subprocess.run(
        [str(server_bin), "--list-devices"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    print(f"[Phase 1] llama-server --list-devices (rc={proc.returncode}):\n{combined}", flush=True)
    return _has_cuda_device_output(combined)


def _build_llama_server_cuda(release_tag: str, work_dir: Path) -> tuple[Path, str]:
    """Compile llama-server against the host CUDA toolkit targeting T4 (sm_75)."""
    src_dir = work_dir / "llama_src"
    build_dir = src_dir / "build"
    if src_dir.exists():
        shutil.rmtree(src_dir)
    print(
        f"[Phase 1] Prebuilt CUDA 12.8 binary did not expose CUDA devices; "
        f"building llama-server {release_tag} natively for sm_75...",
        flush=True,
    )
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            release_tag,
            "https://github.com/ggml-org/llama.cpp.git",
            str(src_dir),
        ],
        check=True,
    )
    env = os.environ.copy()
    cuda_bin = Path("/usr/local/cuda/bin")
    if cuda_bin.is_dir():
        env["PATH"] = f"{cuda_bin}:{env.get('PATH', '')}"
    cmake_cmd = [
        "cmake",
        "-S",
        str(src_dir),
        "-B",
        str(build_dir),
        "-DGGML_CUDA=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=75",
        "-DLLAMA_CURL=OFF",
        "-DLLAMA_OPENSSL=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    nvcc = cuda_bin / "nvcc"
    if nvcc.is_file():
        cmake_cmd.append(f"-DCMAKE_CUDA_COMPILER={nvcc}")
    cfg_proc = subprocess.run(cmake_cmd, env=env, capture_output=True, text=True, check=False)
    if cfg_proc.returncode != 0:
        print(
            f"[Phase 1] CMake configure failed:\n{cfg_proc.stdout}\n{cfg_proc.stderr}", flush=True
        )
        cfg_proc.check_returncode()
    jobs = str(max(2, os.cpu_count() or 4))
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "llama-server", "-j", jobs],
        env=env,
        check=True,
    )
    found = list(build_dir.rglob("llama-server"))
    if not found:
        raise RuntimeError("llama-server binary not found after native CUDA build")
    server_bin = found[0]
    server_bin.chmod(0o755)
    lib_path = _collect_so_dirs(build_dir)
    _check_cuda_devices(server_bin, lib_path)
    return server_bin, lib_path


def _ensure_llama_server(
    release_tag: str,
    work_dir: Path,
    *,
    expect_cuda: bool = True,
) -> tuple[Path, str]:
    """Download prebuilt llama.cpp CUDA binary, falling back to native sm_75 CUDA build."""
    bin_root = work_dir / "llama_bin"
    existing = list(bin_root.rglob("llama-server"))
    if existing:
        server_bin = existing[0]
        lib_path = _collect_so_dirs(bin_root)
        if not expect_cuda or _check_cuda_devices(server_bin, lib_path):
            return server_bin, lib_path

    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{release_tag}"
    _download_and_extract_tar_gz(
        f"{base}/llama-{release_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz",
        bin_root,
    )
    _download_and_extract_tar_gz(
        f"{base}/cudart-llama-{release_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz",
        bin_root,
    )
    found = list(bin_root.rglob("llama-server"))
    if not found:
        raise RuntimeError(f"llama-server binary not found after extracting {release_tag}")
    server_bin = found[0]
    server_bin.chmod(0o755)
    lib_path = _collect_so_dirs(bin_root)
    if expect_cuda and not _check_cuda_devices(server_bin, lib_path):
        return _build_llama_server_cuda(release_tag, work_dir)
    return server_bin, lib_path


def _download_qwen4_gguf(repo_id: str, quant: str, model_dir: Path) -> Path:
    """Download both backbone and Engram GGUF shards via huggingface_hub."""
    from huggingface_hub import hf_hub_download

    shard1, shard2 = GGUF_QUANT_SHARDS[quant]
    model_dir.mkdir(parents=True, exist_ok=True)
    p1 = Path(hf_hub_download(repo_id=repo_id, filename=shard1, local_dir=str(model_dir)))
    hf_hub_download(repo_id=repo_id, filename=shard2, local_dir=str(model_dir))
    return p1


def _wait_for_server(base_url: str, timeout_sec: int = 300) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(2.0)
    raise TimeoutError(f"llama-server failed to become healthy within {timeout_sec}s")


def _extract_first_answer_line(raw_content: str) -> str:
    """Extract the first non-empty line, avoiding empty returns on leading newlines."""
    for line in raw_content.splitlines():
        cleaned = line.strip().strip(".").strip()
        if cleaned:
            return cleaned
    return ""


def _query_completion(base_url: str, prompt: str, max_tokens: int = 16) -> str:
    payload = json.dumps(
        {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "stop": ["PREMISE:", "QUESTION:"],
            "cache_prompt": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return _extract_first_answer_line(str(data.get("content", "")))


def _summarize_regime(summary: EvalSummary) -> dict[str, float | int]:
    return {
        "total": summary.total,
        "exact_match_rate": round(summary.exact_match_rate, 4),
        "stale_poison_rate": round(summary.stale_poison_rate, 4),
        "other_error_rate": round(summary.other_error_rate, 4),
    }


def run_llama_cpp_qwen4_probe(
    *,
    params: dict[str, Any],
    seed: int,
    work_dir: Path,
    output_dir: Path,
) -> tuple[dict[str, Any], str]:
    """Run real Qwen4-35B-A3B behavioral + oracle-erasure probe via llama.cpp."""
    hw_desc, total_vram = detect_gpu_hardware()
    quant = select_gguf_quant(total_vram, params.get("gguf_quant"))
    repo_id = str(params.get("gguf_repo", DEFAULT_GGUF_REPO))
    release_tag = str(params.get("llama_cpp_release", DEFAULT_LLAMA_RELEASE))

    print(f"[Phase 1] Hardware: {hw_desc} | Selected GGUF quant: {quant}", flush=True)
    server_bin, lib_dir = _ensure_llama_server(release_tag, work_dir, expect_cuda=total_vram > 0.0)
    model_shard1 = _download_qwen4_gguf(repo_id, quant, work_dir / "qwen4_gguf")

    ctx_size = int(params.get("ctx_size", 8192))
    port = int(params.get("server_port", 8080))
    base_url = f"http://127.0.0.1:{port}"

    env = os.environ.copy()
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{existing_ld}" if existing_ld else str(lib_dir)

    cmd = [
        str(server_bin),
        "-m",
        str(model_shard1),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(ctx_size),
        "-ngl",
        "99",
        "--split-mode",
        "layer",
        "-ot",
        "per_layer_token_embd=CPU",
        "-np",
        "1",
        "-fa",
        "on",
        "--reasoning-budget",
        "0",
        "--no-reasoning-preserve",
    ]
    if ctx_size > 8192:
        cmd.extend(["-ctk", "q8_0", "-ctv", "q8_0"])
    print(f"[Phase 1] Launching llama-server: {' '.join(cmd)}", flush=True)
    log_path = output_dir / "llama_server.log"
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)

    stress_mode = str(params.get("stress_mode", "standard"))
    num_samples = int(params.get("num_samples", 24))
    num_variables = int(params.get("num_variables", 6))
    num_flips = int(params.get("num_flips", 3))
    if stress_mode == "adversarial_long":
        regime_specs: list[dict[str, Any]] = list(
            params.get(
                "adv_regimes",
                [
                    {
                        "name": "adv_8k",
                        "stale_reinforcements": 6,
                        "mid_distractors": 120,
                        "tail_distractors": 260,
                    },
                    {
                        "name": "adv_16k",
                        "stale_reinforcements": 10,
                        "mid_distractors": 240,
                        "tail_distractors": 560,
                    },
                ],
            )
        )
    elif stress_mode == "phase1c_hard":
        regime_specs = list(
            params.get(
                "hard_regimes",
                [
                    {
                        "name": "state_saturation_40v",
                        "kind": "saturation",
                        "num_variables": 40,
                        "flips_per_var": 3,
                        "tail_distractors": 120,
                    },
                    {
                        "name": "cascading_false_premise",
                        "kind": "cascading",
                        "stale_consequence_copies": 8,
                        "mid_distractors": 96,
                        "tail_distractors": 240,
                    },
                ],
            )
        )
    else:
        regime_specs = [
            {
                "name": "dense_short",
                "distractors": int(params.get("short_distractors_per_step", 6)),
            },
            {
                "name": "sparse_long",
                "distractors": int(params.get("long_distractors_per_step", 45)),
            },
        ]

    metrics: dict[str, Any] = {
        "backend": "llama_cpp_gguf",
        "model_repo": repo_id,
        "gguf_quant": quant,
        "llama_cpp_release": release_tag,
        "ctx_size": ctx_size,
        "num_samples_per_regime": num_samples,
    }
    detailed_records: list[dict[str, Any]] = []

    try:
        _wait_for_server(base_url, timeout_sec=360)
        print("[Phase 1] llama-server is healthy. Starting diagnostic evaluation.", flush=True)

        for spec in regime_specs:
            regime_name = str(spec["name"])
            if stress_mode == "adversarial_long":
                samples = generate_adversarial_qsa_stress_dataset(
                    num_samples=num_samples,
                    seed=seed,
                    stale_reinforcements=int(spec["stale_reinforcements"]),
                    mid_distractors=int(spec["mid_distractors"]),
                    tail_distractors=int(spec["tail_distractors"]),
                )
            elif stress_mode == "phase1c_hard":
                kind = str(spec.get("kind", "saturation"))
                if kind == "saturation":
                    samples = generate_state_saturation_dataset(
                        num_samples=num_samples,
                        seed=seed,
                        num_variables=int(spec.get("num_variables", 40)),
                        flips_per_var=int(spec.get("flips_per_var", 3)),
                        tail_distractors=int(spec.get("tail_distractors", 120)),
                    )
                elif kind == "cascading":
                    samples = generate_cascading_false_premise_dataset(
                        num_samples=num_samples,
                        seed=seed,
                        stale_consequence_copies=int(spec.get("stale_consequence_copies", 8)),
                        mid_distractors=int(spec.get("mid_distractors", 96)),
                        tail_distractors=int(spec.get("tail_distractors", 240)),
                    )
                else:
                    raise ValueError(f"Unsupported phase1c_hard regime kind: {kind}")
            else:
                samples = generate_premise_negation_dataset(
                    num_samples=num_samples,
                    seed=seed,
                    num_variables=num_variables,
                    num_flips=num_flips,
                    distractors_per_step=int(spec["distractors"]),
                )
            raw_preds: list[str] = []
            oracle_preds: list[str] = []
            avg_chars = sum(len(s.prompt) for s in samples) / len(samples)

            for idx, sample in enumerate(samples):
                raw_out = _query_completion(base_url, sample.prompt)
                oracle_prompt = oracle_redact_stale_spans(sample)
                oracle_out = _query_completion(base_url, oracle_prompt)
                raw_preds.append(raw_out)
                oracle_preds.append(oracle_out)
                detailed_records.append(
                    {
                        "regime": regime_name,
                        "sample_id": sample.sample_id,
                        "target_variable": sample.target_variable,
                        "expected": sample.expected_answer,
                        "stale_answers": list(sample.stale_answers),
                        "raw_pred": raw_out,
                        "oracle_pred": oracle_out,
                    }
                )
                if (idx + 1) % 8 == 0 or (idx + 1) == len(samples):
                    print(
                        f"[Phase 1] {regime_name}: {idx + 1}/{len(samples)} completed",
                        flush=True,
                    )

            raw_sum = compute_eval_summary(
                raw_preds,
                [s.expected_answer for s in samples],
                [s.stale_answers for s in samples],
            )
            oracle_sum = compute_eval_summary(
                oracle_preds,
                [s.expected_answer for s in samples],
                [s.stale_answers for s in samples],
            )
            metrics[regime_name] = {
                "regime_spec": spec,
                "avg_prompt_chars": round(avg_chars, 1),
                "raw": _summarize_regime(raw_sum),
                "oracle_erased": _summarize_regime(oracle_sum),
                "oracle_em_gain": round(oracle_sum.exact_match_rate - raw_sum.exact_match_rate, 4),
                "poison_reduction": round(
                    raw_sum.stale_poison_rate - oracle_sum.stale_poison_rate, 4
                ),
            }
            (output_dir / "phase1_partial_metrics.json").write_text(
                json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (output_dir / "phase1_predictions.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in detailed_records) + "\n",
                encoding="utf-8",
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_file.close()

    (output_dir / "phase1_predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in detailed_records) + "\n",
        encoding="utf-8",
    )
    return metrics, hw_desc


def write_ledger_record(
    *,
    output_dir: Path,
    run_id: str,
    phase: str,
    variant: str,
    commit_sha: str,
    seed: int,
    hardware: str,
    config_hash: str,
    metrics: dict[str, Any],
) -> Path:
    """Write a strict SSOT ledger JSON file compatible with scripts/verify_ledger.py."""
    output_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": run_id,
        "phase": phase,
        "variant": variant,
        "commit_sha": commit_sha,
        "seed": int(seed),
        "hardware": hardware,
        "config_hash": config_hash,
        "metrics": metrics,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out_path = output_dir / f"{run_id}.json"
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mobius-QSA Phase 1 Diagnostic Probe")
    parser.add_argument("--manifest", type=Path, help="Path to dispatch_manifest.json")
    parser.add_argument(
        "--backend",
        choices=("proxy_qsa", "llama_cpp_gguf"),
        default=None,
        help="Override diagnostic backend",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory to write ledger JSON and diagnostic logs",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/tmp/mobius_qsa_phase1"),
        help="Scratch directory for downloaded binaries and GGUF shards",
    )
    args = parser.parse_args(argv)

    manifest: dict[str, Any] = {}
    if args.manifest and args.manifest.is_file():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    params = dict(manifest.get("params", {}))
    backend = args.backend or str(params.get("backend", "proxy_qsa"))
    run_id = str(manifest.get("run_id", f"phase1-{backend}-local"))
    phase = str(manifest.get("phase", "phase1_diagnosis"))
    variant = str(manifest.get("variant", "qwen4_35b_a3b_qsa_probe"))
    commit_sha = str(manifest.get("commit_sha", "0000000"))
    config_hash = str(manifest.get("config_hash", "local"))
    seed = int(manifest.get("seed", 42))

    if backend == "proxy_qsa":
        metrics = run_proxy_qsa_probe(
            seed=seed,
            num_samples=int(params.get("num_samples", 16)),
            num_variables=int(params.get("num_variables", 4)),
            num_flips=int(params.get("num_flips", 2)),
            distractors_per_step=int(params.get("distractors_per_step", 24)),
        )
        hardware = "CPU (proxy_qsa)"
    else:
        metrics, hardware = run_llama_cpp_qwen4_probe(
            params=params,
            seed=seed,
            work_dir=args.work_dir,
            output_dir=args.output_dir,
        )

    ledger_path = write_ledger_record(
        output_dir=args.output_dir,
        run_id=run_id,
        phase=phase,
        variant=variant,
        commit_sha=commit_sha,
        seed=seed,
        hardware=hardware,
        config_hash=config_hash,
        metrics=metrics,
    )
    print(f"[Phase 1] Ledger written to: {ledger_path}", flush=True)
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
