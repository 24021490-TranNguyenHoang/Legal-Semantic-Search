"""End-to-end execution script for v6 Hybrid Retrieval + Reranker + Consumer + Handoff."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Prevent Python from writing __pycache__ inside immutable v6 dataset directories.
sys.dont_write_bytecode = True

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_BM25_ROOT = Path("unpacked-v6/bm25")
DEFAULT_OUT_DIR = Path("artifacts/v6_hybrid_handoff")
DEFAULT_DOC_OUT = Path("docs/Retrieval_V6_Hybrid_Handoff.md")
DEFAULT_ZIP_OUT = Path("artifacts/vtls-retrieval-v6-hybrid-handoff-001.zip")
PREV_HANDOFF_DIR = Path("artifacts/v6_hybrid_handoff_v2")

DENSE_MODEL_ID = "BAAI/bge-m3"
DENSE_MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
RERANKER_MODEL_ID = "BAAI/bge-reranker-v2-m3"
RERANKER_MODEL_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"

DENSE_MAX_LENGTH = 2048
RERANK_MAX_LENGTH = 1024
RRF_K = 60
RERANK_DEPTH = 30
MEASURED_RUNS = 3
DENSE_CONTROL_FILES = {"dense_manifest.json", "dense_manifest.sha256"}


def sha256_file(path: Path) -> str:
    return hashlib_sha256(path.read_bytes())


def hashlib_sha256(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def canonical_json_sha256(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib_sha256(raw)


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
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_bm25_v2_module(bm25_root: Path):
    adapter_path = bm25_root / "src" / "subset_bm25_v6.py"
    if not adapter_path.exists():
        raise FileNotFoundError(f"Missing official BM25 v2 adapter: {adapter_path}")
    bm25_root_str = str(bm25_root.resolve())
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


def dense_files_inventory(dense_dir: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for p in sorted(dense_dir.rglob("*"), key=lambda x: x.relative_to(dense_dir).as_posix()):
        rel = p.relative_to(dense_dir).as_posix()
        if p.is_file() and rel not in DENSE_CONTROL_FILES:
            items.append({
                "path": rel,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    return items


def build_and_seal_dense_bundle(
    bm25_root: Path,
    bm25_state: dict[str, Any],
    tokenizer: Any,
    model: Any,
    dense_dir: Path,
    batch_size: int = 16,
    max_length: int = DENSE_MAX_LENGTH,
) -> dict[str, Any]:
    import time

    if dense_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing dense bundle dir: {dense_dir}")
    dense_dir.mkdir(parents=True, exist_ok=False)

    mapping = bm25_state["mapping"]
    projected = bm25_state["projected"]
    if len(mapping) != 139 or len(projected) != 139:
        raise ValueError(f"Expected 139 records, got mapping={len(mapping)}, projected={len(projected)}")

    texts: list[str] = []
    for i, (m_row, p_row) in enumerate(zip(mapping, projected)):
        if p_row.get("record_id") != m_row["record_id"]:
            raise ValueError(f"Row {i} record_id mismatch between mapping and projected: {m_row['record_id']} vs {p_row.get('record_id')}")
        texts.append(p_row["text_for_search"])

    t0 = time.perf_counter()
    audit_rows: list[dict[str, Any]] = []
    for m_row, text in zip(mapping, texts):
        tok_ids = tokenizer.encode(text, add_special_tokens=True, truncation=False)
        n_tok = len(tok_ids)
        audit_rows.append({
            "record_id": m_row["record_id"],
            "record_type": m_row["record_type"],
            "law_id": m_row["law_id"],
            "citation_path": m_row["citation_path"],
            "char_count": len(text),
            "bge_m3_token_count": n_tok,
            "exceeds_512": n_tok > 512,
            "exceeds_1024": n_tok > 1024,
            "exceeds_2048": n_tok > 2048,
        })

    emb_batches: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            enc = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            out = model(**enc)
            cls_vec = out.last_hidden_state[:, 0]
            cls_vec = torch.nn.functional.normalize(cls_vec, p=2, dim=1)
            emb_batches.append(cls_vec.cpu().numpy().astype(np.float32))

    embeddings = np.vstack(emb_batches).astype(np.float32)
    encode_elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if embeddings.shape != (139, 1024):
        raise ValueError(f"Expected (139, 1024) embeddings, got {embeddings.shape}")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.all(np.isfinite(embeddings)) or not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Embeddings failed finiteness or L2 unit-norm check")

    emb_path = dense_dir / "embeddings.npy"
    np.save(emb_path, embeddings)
    write_jsonl_lf(dense_dir / "tokenizer_audit.jsonl", audit_rows)

    record_rows: list[dict[str, Any]] = []
    for i, m in enumerate(mapping):
        row_sha = hashlib_sha256(embeddings[i].tobytes())
        record_rows.append({
            "internal_doc_id": i,
            "record_id": m["record_id"],
            "record_type": m["record_type"],
            "source_id": m["source_id"],
            "law_id": m["law_id"],
            "unit_id": m["unit_id"],
            "citation_path": m["citation_path"],
            "content_sha256": m["content_sha256"],
            "payload_sha256": m["payload_sha256"],
            "row_vector_sha256": row_sha,
            "l2_norm": round(float(norms[i]), 6),
        })
    write_jsonl_lf(dense_dir / "records.jsonl", record_rows)

    bm25_manifest = bm25_state["manifest"]
    inv = dense_files_inventory(dense_dir)
    tok_counts = [r["bge_m3_token_count"] for r in audit_rows]

    manifest = {
        "dense_version": "vtls-dense-bge-m3.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "corpus_encode_elapsed_ms": round(encode_elapsed_ms, 3),
        "dataset_version": bm25_manifest["dataset_version"],
        "index_version": bm25_manifest["index_version"],
        "dataset_manifest_sha256": bm25_manifest["dataset_manifest_sha256"],
        "index_manifest_sha256": sha256_file(bm25_root / "index_manifest.json"),
        "search_inputs_sha256": bm25_manifest["search_inputs_sha256"],
        "membership_sha256": bm25_manifest["membership_sha256"],
        "queries_manifest_sha256": bm25_manifest["queries_manifest_sha256"],
        "model_id": DENSE_MODEL_ID,
        "model_revision": DENSE_MODEL_REVISION,
        "tokenizer_id": DENSE_MODEL_ID,
        "tokenizer_revision": DENSE_MODEL_REVISION,
        "pooling": "cls",
        "max_length": max_length,
        "normalized": True,
        "dtype": "float32",
        "num_docs": len(mapping),
        "embedding_dim": 1024,
        "embeddings_npy_sha256": sha256_file(emb_path),
        "records_jsonl_sha256": sha256_file(dense_dir / "records.jsonl"),
        "row_order_sha256": canonical_json_sha256([
            {"internal_doc_id": r["internal_doc_id"], "record_id": r["record_id"], "row_vector_sha256": r["row_vector_sha256"]}
            for r in record_rows
        ]),
        "tokenizer_audit_summary": {
            "total_records": len(mapping),
            "min_tokens": int(min(tok_counts)),
            "median_tokens": int(np.median(tok_counts)),
            "p95_tokens": int(np.percentile(tok_counts, 95)),
            "max_tokens": int(max(tok_counts)),
            "exceeding_512": sum(1 for t in tok_counts if t > 512),
            "exceeding_1024": sum(1 for t in tok_counts if t > 1024),
            "exceeding_2048": sum(1 for t in tok_counts if t > 2048),
        },
        "files": inv,
        "dense_content_sha256": canonical_json_sha256(inv),
    }
    manifest_path = dense_dir / "dense_manifest.json"
    write_json_lf(manifest_path, manifest)
    (dense_dir / "dense_manifest.sha256").write_text(sha256_file(manifest_path) + "\n", encoding="ascii")
    return manifest


def load_and_verify_dense_bundle(bm25_root: Path, bm25_state: dict[str, Any], dense_dir: Path) -> dict[str, Any]:
    manifest_path = dense_dir / "dense_manifest.json"
    sha_path = dense_dir / "dense_manifest.sha256"
    if not manifest_path.exists() or not sha_path.exists():
        raise ValueError(f"Missing dense manifest/sha in {dense_dir}")
    actual_sha = sha256_file(manifest_path)
    expected_sha = sha_path.read_text(encoding="ascii").strip()
    if actual_sha != expected_sha:
        raise ValueError(f"Dense manifest SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")

    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    inv = dense_files_inventory(dense_dir)
    if inv != m.get("files") or canonical_json_sha256(inv) != m.get("dense_content_sha256"):
        raise ValueError("Dense directory inventory/content hash mismatch")

    bm25_m = bm25_state["manifest"]
    if (
        m.get("dataset_manifest_sha256") != bm25_m["dataset_manifest_sha256"]
        or m.get("index_manifest_sha256") != sha256_file(bm25_root / "index_manifest.json")
        or m.get("search_inputs_sha256") != bm25_m["search_inputs_sha256"]
        or m.get("membership_sha256") != bm25_m["membership_sha256"]
        or m.get("queries_manifest_sha256") != bm25_m["queries_manifest_sha256"]
    ):
        raise ValueError("Dense bundle upstream manifest SHA-256 binding mismatch")

    if (
        m.get("model_id") != DENSE_MODEL_ID
        or m.get("model_revision") != DENSE_MODEL_REVISION
        or m.get("tokenizer_revision") != DENSE_MODEL_REVISION
    ):
        raise ValueError("Dense bundle model/tokenizer revision mismatch")

    emb_path = dense_dir / "embeddings.npy"
    records_path = dense_dir / "records.jsonl"
    if sha256_file(emb_path) != m.get("embeddings_npy_sha256") or sha256_file(records_path) != m.get("records_jsonl_sha256"):
        raise ValueError("Dense embeddings/records file SHA-256 mismatch")

    emb = np.load(emb_path)
    records = read_jsonl(records_path)
    mapping = bm25_state["mapping"]
    if emb.shape != (len(mapping), 1024) or emb.dtype != np.float32 or len(records) != len(mapping):
        raise ValueError("Dense embeddings/records shape or dtype mismatch")
    if not np.all(np.isfinite(emb)) or not np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4):
        raise ValueError("Dense vectors not finite L2-normalized")

    for i, (m_row, d_row) in enumerate(zip(mapping, records)):
        if d_row.get("internal_doc_id") != i or d_row.get("record_id") != m_row["record_id"]:
            raise ValueError(f"Dense row {i} record_id/order mismatch")
        if hashlib_sha256(emb[i].tobytes()) != d_row.get("row_vector_sha256"):
            raise ValueError(f"Dense row {i} ({m_row['record_id']}) vector hash mismatch")

    return {"manifest": m, "embeddings": emb, "records": records}


def encode_query(tokenizer: Any, model: Any, query: str, max_length: int = DENSE_MAX_LENGTH) -> np.ndarray:
    with torch.inference_mode():
        enc = tokenizer([query], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        out = model(**enc)
        vec = torch.nn.functional.normalize(out.last_hidden_state[:, 0], p=2, dim=1)[0]
        return vec.cpu().numpy().astype(np.float32)


def run_hybrid_rrf_query(
    bm25_mod: Any,
    bm25_state: dict[str, Any],
    dense_emb: np.ndarray,
    q_tokenizer: Any,
    q_model: Any,
    query: str,
    top_k: int = 10,
    pool_k: int = RERANK_DEPTH,
    rrf_k: int = RRF_K,
) -> dict[str, Any]:
    import time

    t0 = time.perf_counter()
    mapping = bm25_state["mapping"]
    n_docs = len(mapping)

    te0 = time.perf_counter()
    q_vec = encode_query(q_tokenizer, q_model, query, max_length=DENSE_MAX_LENGTH)
    encode_ms = (time.perf_counter() - te0) * 1000.0

    td0 = time.perf_counter()
    d_scores = dense_emb @ q_vec
    d_order = sorted(range(n_docs), key=lambda idx: (-float(d_scores[idx]), mapping[idx]["record_id"]))
    d_rank_map = {mapping[idx]["record_id"]: rank for rank, idx in enumerate(d_order, 1)}
    d_score_map = {mapping[idx]["record_id"]: float(d_scores[idx]) for idx in range(n_docs)}
    dense_ms = (time.perf_counter() - td0) * 1000.0

    tb0 = time.perf_counter()
    b_ans = bm25_mod.search_loaded(bm25_state, query, top_k=n_docs)
    b_rank_map = {h["record_id"]: int(h["rank"]) for h in b_ans["results"]}
    b_score_map = {h["record_id"]: float(h["score"]) for h in b_ans["results"]}
    bm25_ms = (time.perf_counter() - tb0) * 1000.0

    tr0 = time.perf_counter()
    fused: list[dict[str, Any]] = []
    for idx, row in enumerate(mapping):
        rid = row["record_id"]
        br = b_rank_map.get(rid)
        dr = d_rank_map.get(rid)
        rrf_score = (1.0 / (rrf_k + br) if br is not None else 0.0) + (
            1.0 / (rrf_k + dr) if dr is not None else 0.0
        )
        fused.append({
            "internal_doc_id": idx,
            "record_id": rid,
            "record_type": row["record_type"],
            "source_id": row["source_id"],
            "law_id": row["law_id"],
            "unit_id": row["unit_id"],
            "citation_path": row["citation_path"],
            "bm25_rank": br,
            "bm25_score": b_score_map.get(rid, 0.0),
            "dense_rank": dr,
            "dense_score": d_score_map[rid],
            "rrf_score": rrf_score,
        })

    fused.sort(key=lambda x: (-x["rrf_score"], x["dense_rank"] or 999999, x["bm25_rank"] or 999999, x["record_id"]))
    pool: list[dict[str, Any]] = []
    for r_rank, item in enumerate(fused[:pool_k], 1):
        pool.append({
            **item,
            "rrf_rank": r_rank,
            "rank": r_rank,
            "score": item["rrf_score"],
            "score_type": f"rrf_k{rrf_k}",
            "dense_model_id": DENSE_MODEL_ID,
            "dense_model_revision": DENSE_MODEL_REVISION,
            "dataset_version": bm25_state["manifest"]["dataset_version"],
            "index_version": bm25_state["manifest"]["index_version"],
            "experimental": True,
            "release_eligible": False,
        })
    rrf_ms = (time.perf_counter() - tr0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "query": query,
        "results": pool[:top_k],
        "pool": pool,
        "timings_ms": {
            "encode_query_ms": encode_ms,
            "dense_search_ms": dense_ms,
            "bm25_search_ms": bm25_ms,
            "rrf_fusion_ms": rrf_ms,
            "total_ms": total_ms,
        },
    }


def rerank_pool(
    bm25_state: dict[str, Any],
    rerank_tokenizer: Any,
    rerank_model: Any,
    query: str,
    pool: list[dict[str, Any]],
    top_k: int = 10,
    batch_size: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    import math
    import time

    t0 = time.perf_counter()
    projected = bm25_state["projected"]
    indexed = list(enumerate(pool))
    indexed.sort(key=lambda pair: len(projected[pair[1]["internal_doc_id"]]["text_for_search"]))

    logits_by_pos: dict[int, float] = {}
    with torch.inference_mode():
        for start in range(0, len(indexed), batch_size):
            batch = indexed[start : start + batch_size]
            pairs = [(query, projected[cand["internal_doc_id"]]["text_for_search"]) for _, cand in batch]
            enc = rerank_tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=RERANK_MAX_LENGTH,
                return_tensors="pt",
            )
            scores = rerank_model(**enc, return_dict=True).logits.view(-1).float().cpu().tolist()
            for (pos, _), sc in zip(batch, scores):
                logits_by_pos[pos] = float(sc)

    annotated: list[dict[str, Any]] = []
    for pos, cand in enumerate(pool):
        logit = logits_by_pos[pos]
        prob = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit))))
        annotated.append({
            **cand,
            "reranker_logit": logit,
            "reranker_prob": prob,
        })

    annotated.sort(key=lambda x: (-x["reranker_logit"], x["rrf_rank"], x["record_id"]))
    for final_rank, item in enumerate(annotated, 1):
        item["final_rerank_rank"] = final_rank
        item["in_final_top10"] = final_rank <= top_k

    top10: list[dict[str, Any]] = []
    for item in annotated[:top_k]:
        top10.append({
            **{k: item[k] for k in [
                "record_id", "record_type", "source_id", "law_id", "unit_id", "citation_path",
                "bm25_rank", "bm25_score", "dense_rank", "dense_score", "rrf_rank", "rrf_score",
                "reranker_logit", "reranker_prob",
            ]},
            "rank": item["final_rerank_rank"],
            "score": item["reranker_logit"],
            "score_type": "bge_reranker_v2_m3_logit",
            "reranker_model_id": RERANKER_MODEL_ID,
            "reranker_model_revision": RERANKER_MODEL_REVISION,
            "dataset_version": bm25_state["manifest"]["dataset_version"],
            "index_version": bm25_state["manifest"]["index_version"],
            "experimental": True,
            "release_eligible": False,
        })

    rerank_ms = (time.perf_counter() - t0) * 1000.0
    return top10, annotated, rerank_ms


def pct(vals: list[float], q: float) -> float:
    return round(float(np.percentile(np.array(vals, dtype=np.float64), q)), 3)


def main() -> int:
    import time

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bm25-root", type=Path, default=DEFAULT_BM25_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--doc-out", type=Path, default=DEFAULT_DOC_OUT)
    parser.add_argument("--zip-out", type=Path, default=DEFAULT_ZIP_OUT)
    parser.add_argument("--prev-handoff-dir", type=Path, default=PREV_HANDOFF_DIR)
    args = parser.parse_args()

    zip_sha_path = args.zip_out.with_suffix(".zip.sha256")
    for p in [args.out_dir, args.doc_out, args.zip_out, zip_sha_path]:
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing output target: {p}")

    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "runs").mkdir()
    (args.out_dir / "benchmark").mkdir()
    (args.out_dir / "evidence").mkdir()

    t_load0 = time.perf_counter()
    bm25_mod = load_bm25_v2_module(args.bm25_root)
    bm25_state = bm25_mod.load_index(args.bm25_root)
    bm25_load_ms = (time.perf_counter() - t_load0) * 1000.0
    queries = bm25_mod.query_set(args.bm25_root / "queries", bm25_state["manifest"]["queries_manifest_sha256"])

    t_dload0 = time.perf_counter()
    dense_tok = AutoTokenizer.from_pretrained(DENSE_MODEL_ID, revision=DENSE_MODEL_REVISION, local_files_only=True)
    dense_model = AutoModel.from_pretrained(DENSE_MODEL_ID, revision=DENSE_MODEL_REVISION, local_files_only=True)
    dense_model.eval()
    dense_model_load_ms = (time.perf_counter() - t_dload0) * 1000.0

    dense_dir = args.out_dir / "dense_bge_m3"
    dense_manifest = build_and_seal_dense_bundle(
        args.bm25_root, bm25_state, dense_tok, dense_model, dense_dir, max_length=DENSE_MAX_LENGTH
    )
    verified_dense = load_and_verify_dense_bundle(args.bm25_root, bm25_state, dense_dir)
    dense_emb = verified_dense["embeddings"]

    # Warmup
    for q in queries:
        _ = bm25_mod.search_loaded(bm25_state, q["query"], top_k=10)
        _ = run_hybrid_rrf_query(bm25_mod, bm25_state, dense_emb, dense_tok, dense_model, q["query"], top_k=10)

    bm25_lat: list[float] = []
    hyb_lat: list[float] = []
    raw_rows: list[dict[str, Any]] = []
    for run_idx in range(1, MEASURED_RUNS + 1):
        for q in queries:
            tb0 = time.perf_counter()
            _ = bm25_mod.search_loaded(bm25_state, q["query"], top_k=10)
            bm25_ms = (time.perf_counter() - tb0) * 1000.0
            bm25_lat.append(bm25_ms)
            raw_rows.append({"mode": "bm25_only", "run_index": run_idx, "query_id": q["query_id"], "total_ms": round(bm25_ms, 4)})

            hr = run_hybrid_rrf_query(bm25_mod, bm25_state, dense_emb, dense_tok, dense_model, q["query"], top_k=10)
            h_ms = float(hr["timings_ms"]["total_ms"])
            hyb_lat.append(h_ms)
            raw_rows.append({
                "mode": "hybrid_rrf",
                "run_index": run_idx,
                "query_id": q["query_id"],
                **{k: round(float(v), 4) for k, v in hr["timings_ms"].items()},
            })

    bm25_top10: list[dict[str, Any]] = []
    dense_top10: list[dict[str, Any]] = []
    hyb_rrf_top10: list[dict[str, Any]] = []
    pools_by_qid: dict[str, dict[str, Any]] = {}
    mapping = bm25_state["mapping"]

    for q in queries:
        qid = q["query_id"]
        b_res = bm25_mod.search_loaded(bm25_state, q["query"], top_k=10)
        for h in b_res["results"]:
            bm25_top10.append({"query_id": qid, "batch_group": q["batch_group"], **h})

        qv = encode_query(dense_tok, dense_model, q["query"], max_length=DENSE_MAX_LENGTH)
        d_scores = dense_emb @ qv
        d_order = sorted(range(len(mapping)), key=lambda i: (-float(d_scores[i]), mapping[i]["record_id"]))
        for rank, idx in enumerate(d_order[:10], 1):
            row = mapping[idx]
            dense_top10.append({
                "query_id": qid,
                "batch_group": q["batch_group"],
                **{k: row[k] for k in ["record_id", "record_type", "source_id", "law_id", "unit_id", "citation_path"]},
                "rank": rank,
                "score": float(d_scores[idx]),
                "score_type": "bge_m3_cosine",
            })

        hr = run_hybrid_rrf_query(bm25_mod, bm25_state, dense_emb, dense_tok, dense_model, q["query"], top_k=10, pool_k=RERANK_DEPTH)
        for h in hr["results"]:
            hyb_rrf_top10.append({"query_id": qid, "batch_group": q["batch_group"], **h})
        pools_by_qid[qid] = {"pool": hr["pool"], "hyb_ms": hr["timings_ms"]["total_ms"]}

    del dense_model, dense_tok
    gc.collect()

    t_rload0 = time.perf_counter()
    rerank_tok = AutoTokenizer.from_pretrained(RERANKER_MODEL_ID, revision=RERANKER_MODEL_REVISION, local_files_only=True)
    rerank_model = AutoModelForSequenceClassification.from_pretrained(
        RERANKER_MODEL_ID, revision=RERANKER_MODEL_REVISION, local_files_only=True
    )
    rerank_model.eval()
    rerank_load_ms = (time.perf_counter() - t_rload0) * 1000.0

    # Warmup reranker
    for q in queries[:2]:
        _ = rerank_pool(bm25_state, rerank_tok, rerank_model, q["query"], pools_by_qid[q["query_id"]]["pool"], top_k=10)

    hyb_rerank_top10: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    e2e_rerank_lat: list[float] = []
    for q in queries:
        qid = q["query_id"]
        t10, ann, r_ms = rerank_pool(bm25_state, rerank_tok, rerank_model, q["query"], pools_by_qid[qid]["pool"], top_k=10)
        e2e_rerank_lat.append(pools_by_qid[qid]["hyb_ms"] + r_ms)
        for h in t10:
            hyb_rerank_top10.append({"query_id": qid, "batch_group": q["batch_group"], **h})
        for cand in ann:
            audit_rows.append({
                "query_id": qid,
                "batch_group": q["batch_group"],
                "query": q["query"],
                "rrf_rank": cand["rrf_rank"],
                "record_id": cand["record_id"],
                "record_type": cand["record_type"],
                "unit_id": cand["unit_id"],
                "citation_path": cand["citation_path"],
                "bm25_rank": cand["bm25_rank"],
                "dense_rank": cand["dense_rank"],
                "rrf_score": cand["rrf_score"],
                "reranker_logit": cand["reranker_logit"],
                "reranker_prob": cand["reranker_prob"],
                "final_rerank_rank": cand["final_rerank_rank"],
                "in_final_top10": cand["in_final_top10"],
            })

    write_jsonl_lf(args.out_dir / "runs" / "bm25_only.top10.jsonl", bm25_top10)
    write_jsonl_lf(args.out_dir / "runs" / "dense_only.top10.jsonl", dense_top10)
    write_jsonl_lf(args.out_dir / "runs" / "hybrid_rrf.top10.jsonl", hyb_rrf_top10)
    write_jsonl_lf(args.out_dir / "runs" / "hybrid_rrf_rerank.top10.jsonl", hyb_rerank_top10)
    write_jsonl_lf(args.out_dir / "runs" / "rrf_top30_rerank_audit.50q.jsonl", audit_rows)

    prev_runs = args.prev_handoff_dir / "runs"
    if not prev_runs.exists():
        print(f"[WARN] Previous runs directory not found: {prev_runs}; diff_vs_prev will be empty.")
    diff_prev: list[dict[str, Any]] = []
    if prev_runs.exists():
        for mode in ["bm25_only", "dense_only", "hybrid_rrf", "hybrid_rrf_rerank"]:
            old_path = prev_runs / f"{mode}.top10.jsonl"
            new_path = args.out_dir / "runs" / f"{mode}.top10.jsonl"
            if not old_path.exists():
                continue
            old_g: dict[str, dict[str, int]] = {}
            for r in read_jsonl(old_path):
                old_g.setdefault(r["query_id"], {})[r["record_id"]] = int(r["rank"])
            new_g: dict[str, dict[str, int]] = {}
            for r in read_jsonl(new_path):
                new_g.setdefault(r["query_id"], {})[r["record_id"]] = int(r["rank"])
            for q in queries:
                qid = q["query_id"]
                om = old_g.get(qid, {})
                nm = new_g.get(qid, {})
                for rid in sorted(set(om) | set(nm)):
                    if om.get(rid) != nm.get(rid):
                        diff_prev.append({
                            "mode": mode,
                            "query_id": qid,
                            "batch_group": q["batch_group"],
                            "record_id": rid,
                            "prev_rank": om.get(rid),
                            "new_rank": nm.get(rid),
                            "relevance": None,
                        })
    write_jsonl_lf(args.out_dir / "runs" / "top10_diff_vs_prev.jsonl", diff_prev)

    unique_rids = sorted({r["record_id"] for r in (bm25_top10 + dense_top10 + hyb_rrf_top10 + hyb_rerank_top10)})
    hydrated: list[dict[str, Any]] = []
    for rid in unique_rids:
        wrapped = bm25_mod.read_loaded(bm25_state, rid)
        det = wrapped["dataset_response"]
        req = det["required_read"]
        hydrated.append({
            "record_id": det["record_id"],
            "record_type": det["record_type"],
            "unit_reads_count": len(req["unit_reads"]),
            "supporting_records_count": len(req["supporting_records"]),
            "bindings_count": len(req["bindings"]),
            "dataset_response_sha256": wrapped["dataset_response_sha256"],
        })
    write_json_lf(args.out_dir / "evidence" / "consumer_hydration_summary.json", {
        "hydrated_count": len(hydrated),
        "records": hydrated,
    })

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "bm25_root": str(args.bm25_root.resolve()),
        "load_timings_ms": {
            "bm25_v2_load_ms": round(bm25_load_ms, 3),
            "bge_m3_load_ms": round(dense_model_load_ms, 3),
            "bge_reranker_v2_m3_load_ms": round(rerank_load_ms, 3),
        },
        "dense_manifest": dense_manifest,
        "latency": {
            "bm25_only": {"n": len(bm25_lat), "p50_ms": pct(bm25_lat, 50), "p95_ms": pct(bm25_lat, 95)},
            "hybrid_rrf": {"n": len(hyb_lat), "p50_ms": pct(hyb_lat, 50), "p95_ms": pct(hyb_lat, 95)},
            "hybrid_rrf_rerank_e2e": {"n": len(e2e_rerank_lat), "p50_ms": pct(e2e_rerank_lat, 50), "p95_ms": pct(e2e_rerank_lat, 95)},
        },
        "diff_vs_prev_count": len(diff_prev),
    }
    write_json_lf(args.out_dir / "benchmark" / "summary.json", summary)
    write_jsonl_lf(args.out_dir / "benchmark" / "latency_raw.jsonl", raw_rows)

    all_files = sorted(
        [p for p in args.out_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"],
        key=lambda p: p.relative_to(args.out_dir).as_posix(),
    )
    sha_lines = [f"{sha256_file(p)}  {p.relative_to(args.out_dir).as_posix()}" for p in all_files]
    with (args.out_dir / "SHA256SUMS.txt").open("w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(sha_lines) + "\n")

    doc_text = (
        f"# VTLS Retrieval v6 Pipeline Summary\n\n"
        f"- Generated at: `{summary['created_at']}`\n"
        f"- BM25 root: `{summary['bm25_root']}`\n"
        f"- Dense max_length: `{DENSE_MAX_LENGTH}`\n"
        f"- BM25 p50/p95: `{summary['latency']['bm25_only']['p50_ms']}` / `{summary['latency']['bm25_only']['p95_ms']}` ms\n"
        f"- Hybrid RRF p50/p95: `{summary['latency']['hybrid_rrf']['p50_ms']}` / `{summary['latency']['hybrid_rrf']['p95_ms']}` ms\n"
        f"- Hybrid + Rerank e2e p50/p95: `{summary['latency']['hybrid_rrf_rerank_e2e']['p50_ms']}` / `{summary['latency']['hybrid_rrf_rerank_e2e']['p95_ms']}` ms\n"
    )
    args.doc_out.parent.mkdir(parents=True, exist_ok=True)
    args.doc_out.write_text(doc_text, encoding="utf-8", newline="\n")

    args.zip_out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(args.out_dir.rglob("*"), key=lambda x: x.relative_to(args.out_dir).as_posix()):
            if p.is_file():
                zf.write(p, arcname=f"{args.out_dir.name}/{p.relative_to(args.out_dir).as_posix()}")
        zf.write(args.doc_out, arcname=args.doc_out.name)
    zip_sha = sha256_file(args.zip_out)
    zip_sha_path.write_text(f"{zip_sha}  {args.zip_out.name}\n", encoding="ascii", newline="\n")

    print(f"Done. ZIP: {args.zip_out} | SHA-256: {zip_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())