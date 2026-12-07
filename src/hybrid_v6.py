"""Pinned v6 Hybrid Retrieval + Cross-Encoder Reranker adapter (bm25s + BAAI/bge-m3 + RRF + bge-reranker-v2-m3)."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Prevent Python from writing __pycache__ inside immutable v6 dataset directories.
sys.dont_write_bytecode = True

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

DENSE_VERSION = "vtls-dense-bge-m3.v1"
HANDOFF_VERSION = "vtls-retrieval-v6-hybrid-handoff.v3"
DATASET_VERSION = "vtls-subset-experimental.v6-candidate.1"
INDEX_VERSION = "vtls-bm25s-subset.v2"

DENSE_MODEL_ID = "BAAI/bge-m3"
DENSE_MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
RERANKER_MODEL_ID = "BAAI/bge-reranker-v2-m3"
RERANKER_MODEL_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"

EXPECTED_NUM_DOCS = 139
EXPECTED_EMBEDDING_DIM = 1024
DEFAULT_DENSE_MAX_LENGTH = 2048
RRF_K = 60
RERANK_DEPTH = 30
DENSE_CONTROL_FILES = {"dense_manifest.json", "dense_manifest.sha256"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def hashed_obj(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def write_json_lf(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_jsonl_lf(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def dense_inventory(root: Path) -> list[dict[str, Any]]:
    items = []
    for p in sorted(root.rglob("*"), key=lambda x: x.relative_to(root).as_posix()):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and rel not in DENSE_CONTROL_FILES:
            items.append({
                "path": rel,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    return items


def collect_environment_info() -> dict[str, Any]:
    cpu_name = platform.processor() or "Unknown"
    ram_gb: float | None = None
    gpu_name = "None"

    if os.name == "nt":
        try:
            ps_script = (
                "$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name); "
                "$cs = (Get-CimInstance Win32_ComputerSystem | Select-Object -First 1 -ExpandProperty TotalPhysicalMemory); "
                "$gpu = ((Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '; '); "
                "@{ cpu = $cpu; ram_gb = if ($cs) { [math]::Round($cs / 1GB, 2) } else { $null }; gpu =$gpu } | ConvertTo-Json -Compress"
            )
            raw = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_script],
                text=True,
                timeout=5,
            ).strip()
            parsed = json.loads(raw)
            if parsed.get("cpu"):
                cpu_name = str(parsed["cpu"]).strip()
            if parsed.get("ram_gb") is not None:
                ram_gb = float(parsed["ram_gb"])
            if parsed.get("gpu"):
                gpu_name = str(parsed["gpu"]).strip()
        except Exception:
            pass

    import bm25s
    import huggingface_hub
    import scipy
    import transformers

    return {
        "hostname": platform.node(),
        "os": platform.platform(),
        "architecture": platform.machine(),
        "cpu_name": cpu_name,
        "cpu_logical_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "gpu": gpu_name,
        "inference_device": "cpu" if not torch.cuda.is_available() else "cuda",
        "cuda_available": bool(torch.cuda.is_available()),
        "python_version": sys.version.split()[0],
        "unicodedata_version": unicodedata.unidata_version,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "bm25s_version": bm25s.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "huggingface_hub_version": huggingface_hub.__version__,
    }


def load_bm25_v2_module(bm25_root: Path):
    bm25_root = Path(bm25_root).resolve()
    adapter_path = bm25_root / "src" / "subset_bm25_v6.py"
    if not adapter_path.exists():
        raise FileNotFoundError(f"Official BM25 v2 adapter not found: {adapter_path}")
    bm25_root_str = str(bm25_root)
    saved_sys_path = list(sys.path)
    saved_src_mods = {k: v for k, v in sys.modules.items() if k == "src" or k.startswith("src.")}
    try:
        for k in list(saved_src_mods):
            del sys.modules[k]
        sys.path.insert(0, bm25_root_str)
        spec = importlib.util.spec_from_file_location("official_subset_bm25_v6", adapter_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = saved_sys_path
        for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
            del sys.modules[k]
        sys.modules.update(saved_src_mods)


def load_bm25_v2_index(bm25_root: Path) -> tuple[Any, dict[str, Any], float]:
    """Load and validate frozen BM25 v2 index + v6 Consumer via official adapter."""
    t0 = time.perf_counter()
    bm25_root = Path(bm25_root).resolve()
    for pyc in bm25_root.rglob("__pycache__"):
        shutil.rmtree(pyc, ignore_errors=True)
    mod = load_bm25_v2_module(bm25_root)
    state = mod.load_index(bm25_root)
    for pyc in bm25_root.rglob("__pycache__"):
        shutil.rmtree(pyc, ignore_errors=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return mod, state, elapsed_ms


def build_query_binding(
    queries_dir: Path,
    bm25_manifest: dict[str, Any],
    queries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Seal query manifest and query list SHA-256 so manifests cannot point to a drifted query file."""
    queries_dir = Path(queries_dir).resolve()
    q_manifest_path = queries_dir / "manifest.json"
    actual_q_manifest_sha = sha256_file(q_manifest_path)
    if actual_q_manifest_sha != bm25_manifest["queries_manifest_sha256"]:
        raise ValueError(
            f"Queries manifest SHA-256 mismatch: expected {bm25_manifest['queries_manifest_sha256']}, got {actual_q_manifest_sha}"
        )
    files_inv = []
    for p in sorted(queries_dir.rglob("*"), key=lambda x: x.relative_to(queries_dir).as_posix()):
        if p.is_file():
            files_inv.append({
                "path": p.relative_to(queries_dir).as_posix(),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    canonical_queries = [
        {"query_id": q["query_id"], "batch_group": q["batch_group"], "query": q["query"]}
        for q in queries
    ]
    return {
        "queries_manifest_sha256": actual_q_manifest_sha,
        "queries_count": len(queries),
        "queries_files": files_inv,
        "queries_files_sha256": hashed_obj(files_inv),
        "queries_canonical_sha256": hashed_obj(canonical_queries),
    }


def load_pinned_dense_encoder(
    model_id: str = DENSE_MODEL_ID,
    revision: str = DENSE_MODEL_REVISION,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Load BAAI/bge-m3 tokenizer and model with strictly pinned revision SHA."""
    if not revision or len(revision) != 40:
        raise ValueError(f"Dense encoder revision must be a 40-char commit SHA, got: {revision!r}")
    t0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, local_files_only=local_files_only
        )
        model = AutoModel.from_pretrained(
            model_id, revision=revision, local_files_only=local_files_only
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load pinned dense encoder {model_id}@{revision} (local_files_only={local_files_only}): {exc}"
        ) from exc
    model.eval()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "model_id": model_id,
        "model_revision": revision,
        "tokenizer_revision": revision,
        "tokenizer": tokenizer,
        "model": model,
        "load_ms": elapsed_ms,
    }


def load_pinned_reranker(
    model_id: str = RERANKER_MODEL_ID,
    revision: str = RERANKER_MODEL_REVISION,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Load BAAI/bge-reranker-v2-m3 tokenizer and cross-encoder with strictly pinned revision SHA."""
    if not revision or len(revision) != 40:
        raise ValueError(f"Reranker revision must be a 40-char commit SHA, got: {revision!r}")
    t0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, local_files_only=local_files_only
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, revision=revision, local_files_only=local_files_only
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load pinned reranker {model_id}@{revision} (local_files_only={local_files_only}): {exc}"
        ) from exc
    model.eval()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "model_id": model_id,
        "model_revision": revision,
        "tokenizer_revision": revision,
        "tokenizer": tokenizer,
        "model": model,
        "load_ms": elapsed_ms,
    }


def generate_and_seal_dense_bundle(
    bm25_state: dict[str, Any],
    encoder_bundle: dict[str, Any],
    query_binding: dict[str, Any],
    out_dense_dir: Path,
    batch_size: int = 8,
    max_length: int = DEFAULT_DENSE_MAX_LENGTH,
) -> dict[str, Any]:
    """Directly encode all 139 pinned v6 records from BAAI/bge-m3 and seal manifest + per-row SHA-256."""
    if out_dense_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing dense bundle directory: {out_dense_dir}")
    out_dense_dir.mkdir(parents=True, exist_ok=False)

    mapping = bm25_state["mapping"]
    projected = bm25_state["projected"]
    if len(mapping) != EXPECTED_NUM_DOCS or len(projected) != EXPECTED_NUM_DOCS:
        raise ValueError(f"Expected {EXPECTED_NUM_DOCS} records, got mapping={len(mapping)}, projected={len(projected)}")

    texts: list[str] = []
    for i, (m_row, p_row) in enumerate(zip(mapping, projected)):
        if p_row.get("record_id") != m_row["record_id"]:
            raise ValueError(f"Projected search_inputs misaligned at row {i}: {p_row.get('record_id')} != {m_row['record_id']}")
        texts.append(p_row["text_for_search"])

    tokenizer = encoder_bundle["tokenizer"]
    model = encoder_bundle["model"]

    t0 = time.perf_counter()
    audit_rows: list[dict[str, Any]] = []
    for m_row, text in zip(mapping, texts):
        untruncated_ids = tokenizer.encode(text, add_special_tokens=True, truncation=False)
        tok_count = len(untruncated_ids)
        audit_rows.append({
            "record_id": m_row["record_id"],
            "token_count": tok_count,
        })