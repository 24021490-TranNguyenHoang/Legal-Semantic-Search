import inspect
import os
import sys
from typing import Any, Callable, Dict, List, Optional

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)
from src.config import get_config
from src.database.qdrant_client import LegalQdrantManager


def _build_qdrant_manager(cfg: Any) -> LegalQdrantManager:
  sig = inspect.signature(LegalQdrantManager.__init__)
  accepted_params = set(sig.parameters.keys()) - {"self"}

  candidate_kwargs: Dict[str, Any] = {
      "host": getattr(cfg, "qdrant_host", None),
      "port": getattr(cfg, "qdrant_port", 6333),
      "path": getattr(cfg, "qdrant_path", None),
      "collection_name": getattr(
          cfg,
          "qdrant_collection",
          getattr(cfg, "collection_name", "legal_vn_traffic"),
      ),
      "vector_size": getattr(
          cfg,
          "qdrant_vector_size",
          getattr(cfg, "embedding_dimension", 768),
      ),
      "create_if_missing": False,
  }

  filtered_kwargs = {
      key: value
      for key, value in candidate_kwargs.items()
      if key in accepted_params
  }
  return LegalQdrantManager(**filtered_kwargs)


class DenseSearcher:
  """Tìm kiếm ngữ nghĩa vector trên Qdrant."""

  def __init__(
      self,
      model_name: Optional[str] = None,
      qdrant_manager: Optional[LegalQdrantManager] = None,
      embed_fn: Optional[Callable[[str], List[float]]] = None,
  ):
    cfg = get_config()
    self.model_name = model_name or getattr(
        cfg,
        "embedding_model_name",
        "bkai-foundation-models/vietnamese-bi-encoder",
    )
    self.vector_size = getattr(
        cfg,
        "qdrant_vector_size",
        getattr(cfg, "embedding_dimension", 768),
    )
    self.qdrant_manager = qdrant_manager or _build_qdrant_manager(cfg)
    self._embed_fn = embed_fn
    self._model: Any = None

  def _encode_query(self, query_text: str) -> List[float]:
    if self._embed_fn is not None:
      vec = self._embed_fn(query_text)
      return [float(x) for x in vec]

    if self._model is None:
      from sentence_transformers import SentenceTransformer

      self._model = SentenceTransformer(self.model_name)

    vec = self._model.encode(query_text, normalize_embeddings=True)
    if hasattr(vec, "tolist"):
      vec = vec.tolist()
    return [float(x) for x in vec]

  def search(
      self,
      query_text: str,
      document_id_filter: Optional[str] = None,
      law_type_filter: Optional[str] = None,
      year_filter: Optional[int] = None,
      top_k: int = 3,
  ) -> List[Dict[str, Any]]:
    if not query_text or not query_text.strip() or top_k <= 0:
      return []

    query_vector = self._encode_query(query_text)
    search_fn = self.qdrant_manager.search_with_filter
    sig = inspect.signature(search_fn)
    params = sig.parameters

    kwargs: Dict[str, Any] = {}
    if "query_vector" in params:
      kwargs["query_vector"] = query_vector
    elif "vector" in params:
      kwargs["vector"] = query_vector

    if "top_k" in params:
      kwargs["top_k"] = top_k
    elif "limit" in params:
      kwargs["limit"] = top_k

    if "document_id_filter" in params:
      kwargs["document_id_filter"] = document_id_filter
    elif "doc_id" in params:
      kwargs["doc_id"] = document_id_filter

    if "law_type_filter" in params:
      kwargs["law_type_filter"] = law_type_filter
    elif "law_type" in params:
      kwargs["law_type"] = law_type_filter

    if "year_filter" in params:
      kwargs["year_filter"] = year_filter
    elif "year" in params:
      kwargs["year"] = year_filter

    points = search_fn(**kwargs)

    formatted_results: List[Dict[str, Any]] = []
    for pt in points:
      payload = pt.payload if isinstance(pt.payload, dict) else {}
      formatted_results.append({
          **payload,
          "id": pt.id,
          "score": float(pt.score) if pt.score is not None else 0.0,
          "search_mode": "dense",
      })
    return formatted_results