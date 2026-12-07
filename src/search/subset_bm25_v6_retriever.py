import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_ZIP = Path("G:/BTL-CacVanDeKHMT/demo-v6-assets/vtls-bm25s-subset-v2-001.zip")
DEFAULT_CACHE = Path("G:/BTL-CacVanDeKHMT/Legal-Semantic-Search/artifacts/bm25_demo_cache")
REPO_ROOT = Path(__file__).resolve().parents[2]


def _extract_fine_amount(text: str) -> Optional[str]:
    m = re.search(
        r"Phạt (?:tiền|liền)\s+từ\s+([\d\.]+)\s*đồng\s+đến\s+([\d\.]+)\s*đồng",
        text,
        re.IGNORECASE,
    )
    if m:
        return f"{m.group(1)}đ - {m.group(2)}đ"
    m2 = re.search(r"Phạt (?:tiền|liền)\s+([\d\.]+)\s*đồng", text, re.IGNORECASE)
    if m2:
        return f"{m2.group(1)}đ"
    return None


def _highlight_exact_violation(text: str, exact_phrases: List[str]) -> str:
    if not exact_phrases:
        return text
    highlighted = text
    for p in exact_phrases:
        pattern = re.compile(re.escape(p), re.IGNORECASE)
        highlighted = pattern.sub(
            f"<mark style='background-color: #ffeb3b; padding: 2px 4px; border-radius: 3px;'>{p}</mark>",
            highlighted,
        )
    return highlighted


class SubsetBM25V6Retriever:
    """Retriever gọi BM25 v6 ở tiến trình riêng để tránh xung đột gói `src`."""

    def __init__(
        self,
        zip_path: Optional[str | Path] = None,
        cache_dir: Optional[str | Path] = None,
    ) -> None:
        env_zip = os.environ.get("VTLS_BM25_ZIP")
        env_cache = os.environ.get("VTLS_BM25_CACHE_DIR")

        self.zip_path = Path(zip_path or env_zip or DEFAULT_ZIP).resolve()
        self.cache_dir = Path(cache_dir or env_cache or DEFAULT_CACHE).resolve()
        self._target_count: Optional[int] = None

    def _run_worker(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        # Chỉ đưa REPO_ROOT vào PYTHONPATH để import demo_sandbox, nhưng KHÔNG import bất kỳ src.* nào trước load_backend
        env["PYTHONPATH"] = str(REPO_ROOT)

        code = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "from demo_sandbox import backend as v6_backend\n"
            "req = json.loads(sys.stdin.read())\n"
            "b = v6_backend.load_backend(Path(req['zip_path']), Path(req['cache_dir']))\n"
            "mode = req.get('mode', 'search')\n"
            "if mode == 'info':\n"
            "    out = {'target_count': b.target_count}\n"
            "else:\n"
            "    hits = b.search(req['query'], req['top_k'])\n"
            "    if isinstance(hits, dict):\n"
            "        hits = hits.get('results') or hits.get('items') or []\n"
            "    enriched = []\n"
            "    for h in list(hits)[:req['top_k']]:\n"
            "        item = dict(h) if isinstance(h, dict) else {'raw': h}\n"
            "        rid = item.get('record_id') or item.get('id') or item.get('chunk_id')\n"
            "        if rid:\n"
            "            try:\n"
            "                detail = b.read(rid)\n"
            "                if isinstance(detail, dict):\n"
            "                    item = {**detail, **item}\n"
            "            except Exception:\n"
            "                pass\n"
            "        enriched.append(item)\n"
            "    out = {'target_count': b.target_count, 'results': enriched}\n"
            "print(json.dumps(out, ensure_ascii=False, default=str))\n"
        )

        proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-c", code],
            input=json.dumps(payload, ensure_ascii=False),
            text=True,
            encoding="utf-8",
            capture_output=True,
            env=env,
            cwd=str(REPO_ROOT),
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"BM25 v6 worker lỗi: {proc.stderr.strip() or proc.stdout.strip()}")
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        return json.loads(lines[-1])

    @property
    def target_count(self) -> int:
        if self._target_count is None:
            info = self._run_worker({
                "mode": "info",
                "zip_path": str(self.zip_path),
                "cache_dir": str(self.cache_dir),
            })
            self._target_count = int(info["target_count"])
        return self._target_count

    def _normalize_hit(
        self,
        raw: Dict[str, Any],
        exact_phrases: List[str],
    ) -> Dict[str, Any]:
        record_id = (
            raw.get("record_id")
            or raw.get("id")
            or raw.get("chunk_id")
            or ""
        )
        citation = (
            raw.get("citation_path")
            or raw.get("path")
            or raw.get("title")
            or str(record_id)
        )
        text = (
            raw.get("original_text")
            or raw.get("text")
            or raw.get("content")
            or raw.get("excerpt")
            or ""
        )
        law_id = str(raw.get("law_id") or raw.get("doc_id") or "")
        score = float(raw.get("score", 0.0) or 0.0)

        if "Điều 6" in citation:
            vehicle_type = "🚗 Xe ô tô"
        elif "Điều 7" in citation:
            vehicle_type = "🏍️ Xe mô tô, xe gắn máy"
        elif "Điều 8" in citation:
            vehicle_type = "🚜 Xe máy chuyên dùng"
        elif "Điều 9" in citation:
            vehicle_type = "🚲 Xe đạp, xe thô sơ"
        elif "Điều 10" in citation:
            vehicle_type = "🚶 Người đi bộ"
        else:
            vehicle_type = "⚖️ Quy định chung"

        return {
            **raw,
            "chunk_id": record_id,
            "record_id": record_id,
            "law_id": law_id,
            "citation_path": citation,
            "original_text": text,
            "score": score,
            "exact_match": any(p.lower() in text.lower() for p in exact_phrases) if exact_phrases else False,
            "fine_amount": _extract_fine_amount(text),
            "vehicle_type": vehicle_type,
            "highlighted_text": _highlight_exact_violation(text, exact_phrases),
        }

    def search(
        self,
        query: str,
        top_k: int = 3,
        analysis: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        exact_phrases = (analysis or {}).get("exact_phrases", [])
        data = self._run_worker({
            "mode": "search",
            "zip_path": str(self.zip_path),
            "cache_dir": str(self.cache_dir),
            "query": query,
            "top_k": top_k,
        })
        if "target_count" in data:
            self._target_count = int(data["target_count"])
        raw_hits = data.get("results") or []
        return [self._normalize_hit(h, exact_phrases) for h in list(raw_hits)[:top_k]]
