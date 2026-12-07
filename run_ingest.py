from collections import Counter
import json
import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from src.config import (
    CHUNKS_FILE,
    CHUNKS_JSON_FILE,
    CLEANED_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    QDRANT_PATH,
    get_config,
)
from src.ingestion.chunker import assign_unique_chunk_ids, parse_and_chunk


def main():
  cfg = get_config()
  print(
      "🚀 Bắt đầu quá trình nạp tài liệu vào Qdrant local"
      f" ({cfg.collection_name})..."
  )

  cleaned_dir = str(cfg.cleaned_dir)
  if not os.path.exists(cleaned_dir):
    print(f"❌ Không tìm thấy thư mục: {cleaned_dir}")
    return

  all_files = sorted(f for f in os.listdir(cleaned_dir) if f.endswith(".txt"))
  if not all_files:
    print(f"❌ Không tìm thấy file văn bản .txt nào trong {cleaned_dir}")
    return

  all_chunks = []
  seen_counts = Counter()
  for filename in all_files:
    file_path = os.path.join(cleaned_dir, filename)
    print(f"📂 Đang xử lý file và trích xuất Metadata: {filename}")
    chunks = parse_and_chunk(file_path, seen_counts=seen_counts)
    all_chunks.extend(chunks)

  assign_unique_chunk_ids(all_chunks, seen_counts=Counter())
  unique_ids = {c.get("chunk_id") for c in all_chunks}
  print(
      f"📦 Tổng cộng đã gom {len(all_chunks)} chunks"
      f" ({len(unique_ids)} chunk_id duy nhất)."
  )

  os.makedirs(cfg.qdrant_path, exist_ok=True)
  client = QdrantClient(path=cfg.qdrant_path)

  print(f"🧠 Đang tải mô hình embedding: {cfg.embedding_model_name}...")
  model = SentenceTransformer(cfg.embedding_model_name)
  vector_size = model.get_embedding_dimension()

  if client.collection_exists(cfg.collection_name):
    client.delete_collection(collection_name=cfg.collection_name)

  client.create_collection(
      collection_name=cfg.collection_name,
      vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
  )

  texts_to_embed = [
      chunk.get("enriched_text") or chunk.get("original_text", "")
      for chunk in all_chunks
  ]
  vectors = model.encode(texts_to_embed, show_progress_bar=True).tolist()

  points = [
      PointStruct(id=i, vector=vector, payload=chunk)
      for i, (chunk, vector) in enumerate(zip(all_chunks, vectors))
  ]

  client.upsert(collection_name=cfg.collection_name, points=points)
  print(
      f"✅ Đã nạp thành công {len(points)} vectors vào {cfg.qdrant_path}"
      f" (collection: {cfg.collection_name})!"
  )

  os.makedirs(os.path.dirname(cfg.chunks_file), exist_ok=True)
  with open(cfg.chunks_file, "w", encoding="utf-8", newline="\n") as f:
    for chunk in all_chunks:
      f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

  os.makedirs(os.path.dirname(cfg.chunks_json_file), exist_ok=True)
  with open(cfg.chunks_json_file, "w", encoding="utf-8") as f:
    json.dump(all_chunks, f, ensure_ascii=False, indent=2)

  print(
      f"💾 Đã lưu dữ liệu chunks tại {cfg.chunks_file} và"
      f" {cfg.chunks_json_file}!"
  )


if __name__ == "__main__":
  main()