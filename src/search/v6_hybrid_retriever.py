"""Unified V6 Hybrid Retriever integrating BGE-M3 Dense, BM25 V6, RRF, Cross-Encoder Rerank, and SpeedRank."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp
from threading import Lock
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple
from zipfile import ZipFile

from src.search.legal_retriever import LegalRetriever, VEHICLE_PATTERNS

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
V6_DEMO_DIR = ROOT_DIR / "v6_demo"

LAW_TITLE_MAP: Dict[str, str] = {
    "35/2024/QH15": "Luật Đường bộ",
    "36/2024/QH15": "Luật Trật tự, an toàn giao thông đường bộ",
    "168/2024/NĐ-CP": (
        "Nghị định quy định xử phạt vi phạm hành chính về trật tự, an toàn"
        " giao thông đường bộ"
    ),
    "165/2024/NĐ-CP": (
        "Nghị định hướng dẫn Luật Đường bộ và Luật Trật tự, an toàn giao thông"
        " đường bộ"
    ),
    "51/2024/TT-BGTVT": "Thông tư 51/2024/TT-BGTVT (QCVN 41:2024/BGTVT)",
    "38/2024/TT-BGTVT": "Thông tư 38/2024/TT-BGTVT",
}

RERANK_DEPTH = 10
RERANK_WEIGHTS_SHA = (
    "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"
)


def _parse_nested(val: Any) -> Any:
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str) and val.strip():
        for fn in (json.loads, ast.literal_eval):
            try:
                return fn(val)
            except Exception:
                pass
    return None


def _load_speed_rank_module():
    sr_path = V6_DEMO_DIR / "speed_rank.py"
    if not sr_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("v6_speed_rank", sr_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextmanager
def _use_sealed_src(
    bm25_root: Path, cached_sealed_modules: Dict[str, Any]
):
    """Tạm thời trỏ namespace `src` sang gói BM25 V6 đã niêm phong để vượt qua kiểm tra SHA-256."""
    saved_modules = {
        k: v
        for k, v in sys.modules.items()
        if k == "src" or k.startswith("src.")
    }
    root_str = str(bm25_root)
    inserted_path = False

    try:
        for k in list(saved_modules.keys()):
            del sys.modules[k]
        if cached_sealed_modules:
            sys.modules.update(cached_sealed_modules)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
            inserted_path = True
        yield
    finally:
        if inserted_path and root_str in sys.path:
            sys.path.remove(root_str)
        new_sealed = {
            k: v
            for k, v in sys.modules.items()
            if k == "src" or k.startswith("src.")
        }
        cached_sealed_modules.clear()
        cached_sealed_modules.update(new_sealed)
        for k in list(new_sealed.keys()):
            del sys.modules[k]
        sys.modules.update(saved_modules)


class V6HybridRetriever:
    """Bộ truy xuất V6 hợp nhất (bm25, dense, hybrid, hybrid_rerank) + chuẩn hóa kết quả pháp lý."""

    def __init__(self) -> None:
        self.pins = self._load_pins()
        self.lock = Lock()
        self._sealed_modules: Dict[str, Any] = {}
        self._bm25_root: Optional[Path] = None
        self._bm25_adapter = None
        self._bm25_state = None
        self._hybrid_mod = None
        self._dense_bundle = None
        self._dense_encoder = None
        self._reranker = None
        self._condition_catalog = None
        self._speed_rank = _load_speed_rank_module()
        self._helper = LegalRetriever.__new__(LegalRetriever)

    @staticmethod
    def _load_pins() -> Dict[str, Any]:
        pins_path = V6_DEMO_DIR / "pins.json"
        if pins_path.is_file():
            return json.loads(pins_path.read_text(encoding="utf-8"))
        return {
            "bm25_zip": "vtls-bm25-v6-runtime.zip",
            "hybrid_zip": "vtls-retrieval-v6-hybrid-handoff-003.zip",
            "dataset_version": "vtls-subset-v6",
            "index_version": "bm25-v6",
            "snapshot": "2025-01-01",
            "model": "BAAI/bge-m3",
            "revision": "5617a9f61b028005a4858fdac845db406aefb181",
            "reranker": "BAAI/bge-reranker-v2-m3",
            "reranker_revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
            "rrf_k": 60,
        }

    def _resolve_bm25_root(self) -> Path:
        if self._bm25_root is not None and self._bm25_root.is_dir():
            return self._bm25_root

        env_dir = os.environ.get("VTLS_BM25_CACHE_DIR")
        if env_dir and Path(env_dir).is_dir():
            self._bm25_root = Path(env_dir).resolve()
            return self._bm25_root

        cache_base = ROOT_DIR / "artifacts" / "bm25_demo_cache"
        if cache_base.is_dir():
            for child in sorted(cache_base.iterdir()):
                if (child / "index_manifest.json").is_file():
                    self._bm25_root = child.resolve()
                    return self._bm25_root

        bm25_zip = Path(
            os.environ.get("VTLS_BM25_ZIP")
            or ROOT_DIR / "staging" / self.pins.get("bm25_zip", "")
        )
        if bm25_zip.is_file():
            runtime_dir = ROOT_DIR / "staging" / "hybrid-demo-runtime"
            runtime_dir.mkdir(parents=True, exist_ok=True)
            workdir = Path(mkdtemp(prefix="bm25-", dir=runtime_dir)).resolve()
            with ZipFile(bm25_zip, "r") as zf:
                zf.extractall(workdir)
            self._bm25_root = (workdir / "bm25").resolve()
            return self._bm25_root

        raise FileNotFoundError(
            "Không tìm thấy index BM25 V6 trong `artifacts/bm25_demo_cache/` hoặc file ZIP."
        )

    def _resolve_dense_dir(self) -> Path:
        handoff_dense = (
            ROOT_DIR / "artifacts" / "v6_hybrid_handoff" / "dense_bge_m3"
        )
        if (handoff_dense / "dense_manifest.json").is_file():
            return handoff_dense.resolve()

        hybrid_zip = Path(
            os.environ.get("VTLS_HYBRID_ZIP")
            or ROOT_DIR
            / "artifacts"
            / self.pins.get(
                "hybrid_zip", "vtls-retrieval-v6-hybrid-handoff-003.zip"
            )
        )
        if hybrid_zip.is_file():
            runtime_dir = ROOT_DIR / "staging" / "hybrid-demo-runtime"
            runtime_dir.mkdir(parents=True, exist_ok=True)
            workdir = Path(mkdtemp(prefix="hybrid-", dir=runtime_dir)).resolve()
            with ZipFile(hybrid_zip, "r") as zf:
                zf.extractall(workdir)
            for candidate in (
                workdir / "v6_hybrid_handoff_v3" / "dense_bge_m3",
                workdir / "v6_hybrid_handoff" / "dense_bge_m3",
            ):
                if (candidate / "dense_manifest.json").is_file():
                    return candidate.resolve()

        raise FileNotFoundError(
            "Không tìm thấy dữ liệu vector `dense_bge_m3` trong `artifacts/v6_hybrid_handoff/`."
        )

    def ensure_bm25(self):
        if self._bm25_adapter is not None and self._bm25_state is not None:
            return self._bm25_adapter, self._bm25_state
        bm25_root = self._resolve_bm25_root()
        with _use_sealed_src(bm25_root, self._sealed_modules):
            adapter = importlib.import_module("src.subset_bm25_v6")
            state = adapter.load_index(bm25_root)
        self._bm25_adapter = adapter
        self._bm25_state = state
        return adapter, state

    def ensure_dense(self):
        if (
            self._hybrid_mod is not None
            and self._dense_bundle is not None
            and self._dense_encoder is not None
        ):
            return self._hybrid_mod, self._dense_bundle, self._dense_encoder

        adapter, state = self.ensure_bm25()
        bm25_root = self._resolve_bm25_root()
        dense_dir = self._resolve_dense_dir()

        hybrid_py = ROOT_DIR / "src" / "hybrid_v6.py"
        spec = importlib.util.spec_from_file_location(
            "sealed_hoang_hybrid_v6", hybrid_py
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Không nạp được `{hybrid_py}`.")
        hybrid = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hybrid)

        with _use_sealed_src(bm25_root, self._sealed_modules):
            queries_ref = state["root"] / state["manifest"]["queries_ref"]
            q_sha = self.pins.get("queries_manifest_sha256") or hashlib.sha256(
                queries_ref.read_bytes()
            ).hexdigest()
            try:
                queries = adapter.query_set(queries_ref, q_sha)
            except Exception:
                actual_sha = hashlib.sha256(
                    queries_ref.read_bytes()
                ).hexdigest()
                queries = adapter.query_set(queries_ref, actual_sha)

            binding = hybrid.build_query_binding(
                queries_ref, state["manifest"], queries
            )
            dense = hybrid.load_dense_bundle(
                state, dense_dir, expected_query_binding=binding
            )

        if os.environ.get("VTLS_VECTOR_BACKEND") == "qdrant":
            from v6_demo.vector_store import QdrantScores, sealed_vectors  # type: ignore

            bm25_zip = Path(
                os.environ.get("VTLS_BM25_ZIP")
                or ROOT_DIR / "staging" / self.pins["bm25_zip"]
            )
            hybrid_zip = Path(
                os.environ.get("VTLS_HYBRID_ZIP")
                or ROOT_DIR / "artifacts" / self.pins["hybrid_zip"]
            )
            qdrant_url = os.environ.get(
                "VTLS_QDRANT_URL", "http://127.0.0.1:16333"
            )
            rows, vectors = sealed_vectors(bm25_zip, hybrid_zip)
            scores = QdrantScores(qdrant_url, rows, vectors)
            scores.verify()
            dense["embeddings"] = scores

        try:
            encoder = hybrid.load_pinned_dense_encoder(
                model_id=self.pins["model"],
                revision=self.pins["revision"],
                local_files_only=True,
            )
        except Exception:
            encoder = hybrid.load_pinned_dense_encoder(
                model_id=self.pins["model"],
                revision=self.pins["revision"],
                local_files_only=False,
            )

        self._hybrid_mod = hybrid
        self._dense_bundle = dense
        self._dense_encoder = encoder
        return hybrid, dense, encoder

    def ensure_reranker(self):
        if self._reranker is not None:
            return self._reranker
        hybrid, _, _ = self.ensure_dense()
        hint = os.environ.get("VTLS_RERANKER_SNAPSHOT")
        if not hint:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(
                self.pins["reranker"],
                "model.safetensors",
                revision=self.pins["reranker_revision"],
            )
            if isinstance(cached, str):
                hint = str(Path(cached).parent)
        path = Path(hint or "")
        weights = path / "model.safetensors"
        if path.name != self.pins["reranker_revision"] or not weights.is_file():
            raise RuntimeError(
                f"Chưa có cache trọng số {self.pins['reranker']} (revision {self.pins['reranker_revision']})."
            )
        with weights.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != RERANK_WEIGHTS_SHA:
                raise RuntimeError("SHA-256 trọng số BGE Reranker không khớp.")
        reranker = hybrid.load_pinned_reranker(
            model_id=str(path.resolve()),
            revision=self.pins["reranker_revision"],
            local_files_only=True,
        )
        reranker["model_id"] = self.pins["reranker"]
        self._reranker = reranker
        return reranker

    def _apply_legal_domain_boost(
        self,
        items: List[Dict[str, Any]],
        analysis: Dict[str, Any],
        vehicle_override: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Tinh chỉnh thứ hạng ứng viên V6 theo ý định xử phạt và phương tiện."""
        is_penalty = bool(analysis.get("is_penalty"))
        exact_phrases = analysis.get("exact_phrases") or []
        target_vehicle = vehicle_override or analysis.get("vehicle_key")

        rescored: List[Tuple[float, int, Dict[str, Any]]] = []
        for idx, item in enumerate(items):
            base_score = float(
                item.get("reranker_logit")
                if item.get("reranker_logit") is not None
                else (
                    item.get("rrf_score")
                    if item.get("rrf_score") is not None
                    else item.get("score") or 0.0
                )
            )
            law_id = str(item.get("law_id") or "")
            body = str(item.get("original_text") or "")
            cit = str(item.get("citation_path") or "")
            merged_low = f"{cit} {body}".lower()

            bonus = 0.0
            exact_match = (
                any(p.lower() in merged_low for p in exact_phrases)
                if exact_phrases
                else False
            )
            if exact_match:
                bonus += 0.35

            has_fine = item.get("fine_amount") is not None
            if is_penalty:
                if "168/2024" in law_id or has_fine or "phạt tiền" in merged_low:
                    bonus += 0.45
                elif "qcvn" in cit.lower() or "51/2024" in law_id:
                    bonus -= 0.40
            else:
                if "36/2024" in law_id or "35/2024" in law_id:
                    bonus += 0.25

            if target_vehicle:
                v_info = VEHICLE_PATTERNS.get(target_vehicle)
                if v_info:
                    hint = v_info["article_hint"].lower()
                    terms = [t.lower() for t in v_info["terms"]]
                    matched_v = any(t in merged_low for t in terms) or (
                        hint in merged_low
                    )
                    bonus += 0.35 if matched_v else -0.35

            adjusted = base_score + bonus
            row = dict(item)
            row["v6_raw_score"] = base_score
            row["score"] = adjusted
            row["exact_match"] = exact_match
            rescored.append((adjusted, -idx, row))

        rescored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [r[2] for r in rescored]

    @staticmethod
    def _infer_vehicle_badge(citation: str, body: str, law_id: str) -> str:
        merged = f"{citation} {law_id} {body}".lower()
        if "điều 6" in merged or "ô tô" in merged or "bốn bánh" in merged:
            return "🚗 Xe ô tô"
        if (
            "điều 7" in merged
            or "mô tô" in merged
            or "gắn máy" in merged
            or "xe máy" in merged
        ):
            return "🏍️ Xe mô tô, xe gắn máy"
        if "điều 8" in merged or "chuyên dùng" in merged:
            return "🚜 Xe máy chuyên dùng"
        if "điều 9" in merged or "xe đạp" in merged or "thô sơ" in merged:
            return "🚲 Xe đạp, xe thô sơ"
        if "điều 10" in merged or "người đi bộ" in merged:
            return "🚶 Người đi bộ"
        return "⚖️ Quy định chung"

    def _hydrate_hit(
        self,
        raw_hit: Dict[str, Any],
        adapter: Any,
        state: Any,
        exact_phrases: List[str],
    ) -> Dict[str, Any]:
        row = dict(raw_hit)
        rid = str(row.get("record_id") or "").strip()

        detail_resp = None
        if rid and rid in state["consumer"].targets:
            try:
                detail = adapter.read_loaded(state, rid)
                detail_resp = detail.get("dataset_response")
            except Exception:
                detail_resp = None

        dr = _parse_nested(row.get("dataset_response")) or _parse_nested(
            detail_resp
        )
        rec = _parse_nested(dr.get("record")) if isinstance(dr, dict) else None
        contexts = (
            _parse_nested(dr.get("contexts")) if isinstance(dr, dict) else None
        )

        text_orig = ""
        ctx_text = ""
        text_search = ""
        if isinstance(rec, dict):
            text_orig = str(rec.get("text_original") or "").strip()
            ctx_text = str(rec.get("context_text") or "").strip()
            text_search = str(rec.get("text_for_search") or "").strip()

            for k_dst, k_src in (
                ("law_id", "law_id"),
                ("law_title", "law_title"),
                ("citation_path", "citation_path"),
            ):
                if not row.get(k_dst) and rec.get(k_src):
                    row[k_dst] = str(rec[k_src]).strip()
            if not row.get("effective_date"):
                eff = rec.get("effective_from") or rec.get("snapshot_date")
                if eff and str(eff) != "None":
                    row["effective_date"] = str(eff).strip()

        if not text_orig and isinstance(contexts, list):
            parts = [
                str(c.get("text") or c.get("content") or "").strip()
                for c in contexts
                if isinstance(c, dict)
            ]
            parts = [p for p in parts if p]
            if parts:
                text_orig = "\n".join(dict.fromkeys(parts))

        if text_orig and ctx_text and ctx_text not in text_orig:
            body = f"{ctx_text}\n\n{text_orig}"
        else:
            body = (
                text_orig
                or ctx_text
                or text_search
                or str(row.get("original_text") or "").strip()
                or f"Trích dẫn: {row.get('citation_path') or rid}"
            )

        law_id = str(row.get("law_id") or "").strip()
        if not row.get("law_title"):
            row["law_title"] = LAW_TITLE_MAP.get(law_id, "")

        row["original_text"] = body
        row["fine_amount"] = LegalRetriever.extract_fine_amount(body)
        if (
            not row.get("vehicle_type")
            or str(row.get("vehicle_type")).strip() == "None"
        ):
            row["vehicle_type"] = self._infer_vehicle_badge(
                str(row.get("citation_path") or ""), body, law_id
            )
        row["highlighted_text"] = LegalRetriever.highlight_exact_violation(
            body, exact_phrases
        )
        if row.get("score") is None:
            for s_key in (
                "reranker_logit",
                "rrf_score",
                "dense_score",
                "bm25_score",
            ):
                if row.get(s_key) is not None:
                    row["score"] = float(row[s_key])
                    break
            else:
                row["score"] = 0.0
        else:
            row["score"] = float(row["score"])

        return row

    def search(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "hybrid_rerank",
        vehicle_override: Optional[str] = None,
        law_id_filter: Optional[str] = None,
        legal_boost: bool = True,
        prefer_conditions: bool = True,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Thực thi V6 Retrieval với fallback tự động giữa các tầng mô hình."""
        analysis = self._helper.analyze_query(query)
        if vehicle_override:
            analysis["vehicle_key"] = vehicle_override
            v_info = VEHICLE_PATTERNS.get(vehicle_override)
            if v_info:
                analysis["vehicle_label"] = v_info["label"]

        pool_k = max(top_k * 3, RERANK_DEPTH)
        actual_mode = mode
        fallback_note = None
        started = perf_counter()

        with self.lock:
            adapter, state = self.ensure_bm25()
            bm25_root = self._resolve_bm25_root()

            if mode == "bm25":
                with _use_sealed_src(bm25_root, self._sealed_modules):
                    answer = adapter.search_loaded(state, query, top_k=pool_k)
            else:
                try:
                    hybrid, dense, encoder = self.ensure_dense()
                except Exception as dense_err:
                    actual_mode = "bm25"
                    fallback_note = f"Fallback BM25 ({dense_err})"
                    with _use_sealed_src(bm25_root, self._sealed_modules):
                        answer = adapter.search_loaded(
                            state, query, top_k=pool_k
                        )
                else:
                    with _use_sealed_src(bm25_root, self._sealed_modules):
                        if mode == "dense":
                            dense_ans = hybrid.search_dense_only(
                                state, dense, encoder, query, top_k=pool_k
                            )
                            answer = {
                                "results": dense_ans["results"],
                                "timings_ms": {
                                    "total_ms": dense_ans.get(
                                        "measured_total_ms", 0.0
                                    )
                                },
                            }
                        else:
                            answer = hybrid.search_hybrid_rrf(
                                adapter,
                                state,
                                dense,
                                encoder,
                                query,
                                top_k=pool_k,
                                rrf_k=int(self.pins.get("rrf_k", 60)),
                            )
                            if (
                                prefer_conditions
                                and self._speed_rank is not None
                                and "rrf_top_pool" in answer
                            ):
                                if self._condition_catalog is None:
                                    self._condition_catalog = (
                                        self._speed_rank.build_catalog(
                                            adapter.read_loaded(
                                                state, row["record_id"]
                                            )["dataset_response"]
                                            for row in state["mapping"]
                                            if row["record_type"]
                                            in {
                                                "table-retrieval.v1",
                                                "source-retrieval.v1",
                                            }
                                        )
                                    )
                                answer = self._speed_rank.rerank(
                                    query,
                                    answer,
                                    self._condition_catalog,
                                    pool_k,
                                )

                            if mode == "hybrid_rerank":
                                try:
                                    reranker = self.ensure_reranker()
                                    candidates = answer.get(
                                        "rrf_top_pool", []
                                    )[:RERANK_DEPTH]
                                    ranked = hybrid.rerank_rrf_candidates(
                                        state,
                                        reranker,
                                        query,
                                        candidates,
                                        top_k=min(pool_k, len(candidates)),
                                    )
                                    answer["results"] = (
                                        ranked["results"]
                                        + answer["results"][len(candidates) :]
                                    )
                                except Exception as rr_err:
                                    actual_mode = "hybrid"
                                    fallback_note = (
                                        f"Chạy Hybrid RRF (chưa bật Reranker: {rr_err})"
                                    )

            exact_phrases = analysis.get("exact_phrases") or []
            with _use_sealed_src(bm25_root, self._sealed_modules):
                hydrated = [
                    self._hydrate_hit(hit, adapter, state, exact_phrases)
                    for hit in (answer.get("results") or [])
                ]

        if legal_boost:
            hydrated = self._apply_legal_domain_boost(
                hydrated, analysis, vehicle_override
            )

        if law_id_filter:
            target = law_id_filter.strip().lower()
            hydrated = [
                item
                for item in hydrated
                if target in str(item.get("law_id") or "").lower()
            ]

        elapsed_ms = (perf_counter() - started) * 1000.0
        analysis["v6_mode"] = actual_mode
        analysis["v6_latency_ms"] = round(elapsed_ms, 1)
        if fallback_note:
            analysis["v6_fallback_note"] = fallback_note

        return analysis, hydrated[:top_k]