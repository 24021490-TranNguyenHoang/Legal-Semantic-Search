from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from typing import Optional

# Thư mục gốc dự án
BASE_DIR = Path(__file__).resolve().parent.parent

# Đường dẫn dữ liệu
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

CLEANED_DIR = PROCESSED_DIR / "cleaned"
CHUNKS_FILE = PROCESSED_DIR / "corpus_chunks.jsonl"
CHUNKS_JSON_FILE = PROCESSED_DIR / "chunks.json"
BM25_CORPUS_PATH = Path(os.getenv("BM25_CORPUS_PATH", str(CHUNKS_JSON_FILE)))
EMBEDDED_FILE = PROCESSED_DIR / "corpus_embedded.jsonl"

# Cấu hình Vector DB & Model
QDRANT_PATH = str(BASE_DIR / "qdrant_db")
QDRANT_HOST = os.getenv("QDRANT_HOST")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = "legal_vn_traffic"
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", COLLECTION_NAME)
EMBEDDING_MODEL_NAME = "bkai-foundation-models/vietnamese-bi-encoder"
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "3"))

# Prototype parameters retained in stage 1; these are not a validated model release.
EMBEDDING_MAX_LENGTH = 256
EMBEDDING_DIMENSION = 768
QDRANT_VECTOR_SIZE = int(
    os.getenv("QDRANT_VECTOR_SIZE", str(EMBEDDING_DIMENSION))
)
SNAPSHOT_DATE = "2025-01-01"
STAGING_DIR = BASE_DIR / "staging"

# Cấu hình API
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))


@dataclass(frozen=True)
class AppConfig:
  base_dir: Path = BASE_DIR
  data_dir: Path = DATA_DIR
  raw_dir: Path = RAW_DIR
  processed_dir: Path = PROCESSED_DIR
  cleaned_dir: Path = CLEANED_DIR
  chunks_file: Path = CHUNKS_FILE
  chunks_json_file: Path = CHUNKS_JSON_FILE
  bm25_corpus_path: Path = BM25_CORPUS_PATH
  embedded_file: Path = EMBEDDED_FILE
  qdrant_path: str = os.getenv("QDRANT_PATH", QDRANT_PATH)
  qdrant_host: Optional[str] = QDRANT_HOST
  qdrant_port: int = QDRANT_PORT
  collection_name: str = os.getenv("COLLECTION_NAME", COLLECTION_NAME)
  qdrant_collection: str = QDRANT_COLLECTION
  embedding_model_name: str = os.getenv(
      "EMBEDDING_MODEL_NAME", EMBEDDING_MODEL_NAME
  )
  default_top_k: int = DEFAULT_TOP_K
  embedding_max_length: int = EMBEDDING_MAX_LENGTH
  embedding_dimension: int = EMBEDDING_DIMENSION
  qdrant_vector_size: int = QDRANT_VECTOR_SIZE
  snapshot_date: str = SNAPSHOT_DATE
  staging_dir: Path = STAGING_DIR
  api_host: str = API_HOST
  api_port: int = API_PORT


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
  return AppConfig()