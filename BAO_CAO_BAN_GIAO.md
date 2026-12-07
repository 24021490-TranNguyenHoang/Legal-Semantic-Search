# Báo cáo bàn giao (2026-12-07)

## 1. Lỗi gốc đã tìm và sửa
| # | Vấn đề | Nguyên nhân gốc | Sửa |
|---|--------|-----------------|-----|
| 1 | ~50 test lỗi `SCHEMA_MISMATCH`/hash (stage 2/3/4/5A, bm25, subset) | 57 file có hash tính trên bytes LF nhưng thư mục làm việc là CRLF | Chuyển đúng 57 file về LF; ghi chính sách EOL từng file vào `.gitattributes` (35 file giữ CRLF vì hash tính trên CRLF) |
| 2 | 6 file test không thu thập được bằng pytest | Test import test khác theo tên trần | Thêm `tests/conftest.py` |
| 3 | BM25 v6 lỗi trên mọi máy khác | Đường dẫn cứng `G:/BTL-...` | Đường dẫn theo repo + biến `VTLS_BM25_ZIP`; `BM25AssetsMissingError` |
| 4 | API trả 500 + traceback khi thiếu tài nguyên/thư viện | Bắt `Exception` chung | Trả 503 với thông báo rõ (`src/api/main.py`) |
| 5 | `src/frontend/app.py` import streamlit ngay khi import module | Viết lại UI làm mất import lười ở `HEAD` | Proxy `st` lười + `_lazy_cache_resource` (hành vi UI giữ nguyên) |
| 6 | Hybrid nuốt lỗi âm thầm | `except Exception: results = []` | Giữ suy giảm êm, thêm `logger.warning(exc_info=True)` |
| 7 | Test lỗi giả do thiếu file cục bộ | BRD `.docx.md`, `staging/.../bpe.codes`, gói BM25 ZIP không nằm trong ZIP | `skip` có lý do |
| 8 | `requirements.txt` thiếu phụ thuộc | thiếu bm25s, scipy, lxml, pyvi, httpx | Bổ sung; thêm `requirements-dev.txt` |
| 9 | `docker-compose.yml` rỗng, chưa có CI | placeholder | Qdrant compose + `.github/workflows/ci.yml` |

File `.cmd` giữ CRLF. Đã xóa `__pycache__`/`.pyc` (build artifact, sinh lại tự động).

## 2. Kiểm thử đã chạy
- Phân tích cú pháp 225 file `.py`: 0 lỗi; pyflakes: không có tên chưa định nghĩa.
- `pytest tests`: 447 qua, 87 bỏ qua, 1 lỗi (xem mục 4). Trước sửa: 59 lỗi + 34 error.
- `v6_demo`: 14/14 qua (`python -m unittest v6_demo.test_speed_rank v6_demo.test_integration`).
- `SHA256SUMS.txt` của v6_hybrid_handoff: 11/11 khớp; sidecar ZIP khớp.
- Streamlit `AppTest`: bản gốc và bản mới đều render không lỗi, cùng số khối markdown.
- API: thiếu gói BM25 → 503; hybrid thiếu transformers → 503.
- YAML của compose/CI hợp lệ.

## 3. Chưa kiểm thử được (thiếu môi trường/dữ liệu)
- Dense/Hybrid/Reranker thật (cần torch, model, Qdrant), BM25 v6 end-to-end (thiếu `vtls-bm25s-subset-v2-001.zip`).
- `docker compose up` và workflow GitHub Actions chưa chạy thực tế.
- Hiệu năng: không đo. 87 test bị bỏ qua chỉ chạy khi có tài nguyên cục bộ.

## 4. Vấn đề còn tồn tại
- `test_stage1::test_parser_cleaner_algorithms_unchanged` so với `HEAD`; lỗi khi `chunker.py` còn thay đổi chưa commit. Đã kiểm chứng: sau khi commit thì qua (13/13).
- Mỗi lượt tìm BM25 v6 sinh tiến trình Python con và nạp lại chỉ mục; đề xuất worker thường trực (chưa làm vì không kiểm chứng được).
- `src/api/routes/*.py` và `Dockerfile` ở gốc vẫn rỗng.
- Không chạy `git add --renormalize` hay đặt `core.autocrlf=true` (làm hỏng hash).
