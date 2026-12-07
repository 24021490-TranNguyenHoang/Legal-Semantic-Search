import json
import os
import re
from typing import Any, Dict, List, Optional
from rank_bm25 import BM25Okapi

from src.config import get_config


def _tokenize(text: str) -> List[str]:
  tokens = re.findall(r"[0-9A-Za-zÀ-ỹ_]+", (text or "").lower())
  return tokens


class BM25Searcher:

  def __init__(self, corpus_path: Optional[str] = None):
    cfg = get_config()
    default_path = str(cfg.chunks_json_file)
    if not os.path.exists(default_path) and os.path.exists(str(cfg.chunks_file)):
      default_path = str(cfg.chunks_file)

    self.corpus: List[Dict[str, Any]] = []
    self.tokenized_corpus: List[List[str]] = []
    self.bm25: Optional[BM25Okapi] = None
    self.corpus_loaded: bool = False
    self._load_corpus(str(corpus_path) if corpus_path else default_path)

  def _extract_doc_text(self, doc: Dict[str, Any]) -> str:
    for key in (
        "enriched_text",
        "original_text",
        "chunk_text",
        "text",
        "content",
    ):
      val = doc.get(key)
      if isinstance(val, str) and val.strip():
        return val.strip()
    return ""

  def _load_corpus(self, path: str) -> None:
    if os.path.exists(path):
      if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
          self.corpus = [json.loads(line) for line in f if line.strip()]
      else:
        with open(path, "r", encoding="utf-8") as f:
          data = json.load(f)
          self.corpus = data if isinstance(data, list) else data.get("chunks", [])
    else:
      self.corpus = [
          {
              "article_title": "Điều 1. Phạm vi điều chỉnh",
              "original_text": "Luật này quy định về quy tắc giao thông đường bộ...",
              "law_id": "35/2024/QH15",
          },
          {
              "article_title": "Điều 2. Giải thích từ ngữ",
              "original_text": "Phương tiện giao thông đường bộ bao gồm phương tiện giao thông cơ giới...",
              "law_id": "35/2024/QH15",
          },
      ]

    self.tokenized_corpus = []
    for idx, doc in enumerate(self.corpus):
      tokens = _tokenize(self._extract_doc_text(doc))
      if not tokens:
        fallback_token = str(doc.get("chunk_id") or f"doc_{idx}").lower()
        tokens = [fallback_token]
      self.tokenized_corpus.append(tokens)

    if not self.tokenized_corpus:
      raise ValueError(
          f"Corpus BM25 rỗng (0 tài liệu) tại đường dẫn: {path}"
      )

    self.bm25 = BM25Okapi(self.tokenized_corpus)
    self.corpus_loaded = True

  def search(self, query_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
    if not self.bm25 or not query_text or not query_text.strip() or top_k <= 0:
      return []

    tokenized_query = _tokenize(query_text) or query_text.lower().split()
    scores = self.bm25.get_scores(tokenized_query)

    top_indices = sorted(
        range(len(scores)), key=lambda i: scores[i], reverse=True
    )[:top_k]

    results = []
    for idx in top_indices:
      doc = self.corpus[idx].copy()
      doc["score"] = float(scores[idx])
      results.append(doc)
    return results