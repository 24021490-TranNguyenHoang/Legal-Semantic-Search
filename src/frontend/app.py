import html
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import get_config
from src.search.legal_retriever import LegalRetriever
from src.search.v6_hybrid_retriever import LAW_TITLE_MAP, V6HybridRetriever


def _resolve_law_title(row: Dict[str, Any]) -> str:
    existing = str(row.get("law_title") or row.get("document_name") or "").strip()
    if existing:
        return existing
    law_id = str(row.get("law_id") or row.get("document_id") or "").strip()
    if law_id in LAW_TITLE_MAP:
        return LAW_TITLE_MAP[law_id]
    for key, title in LAW_TITLE_MAP.items():
        if key.lower() in law_id.lower():
            return title
    return ""


def _filter_by_law_id(
    items: List[Dict[str, Any]], law_id_filter: Optional[str]
) -> List[Dict[str, Any]]:
    if not law_id_filter:
        return items
    target = law_id_filter.strip().lower()
    return [
        item
        for item in items
        if target
        in str(item.get("law_id") or item.get("document_id") or "").strip().lower()
    ]


def _render_body_html(raw_text: str) -> str:
    text = str(raw_text or "")
    parts = re.split(
        r"(<mark\b[^>]*>.*?</mark>)", text, flags=re.IGNORECASE | re.DOTALL
    )
    out: List[str] = []
    for part in parts:
        if re.match(
            r"^<mark\b[^>]*>.*?</mark>$", part, flags=re.IGNORECASE | re.DOTALL
        ):
            out.append(part)
        else:
            out.append(html.escape(part))
    return "".join(out).replace("\n", "<br>")


def _render_results(
    analysis: Optional[Dict[str, Any]], results: List[Dict[str, Any]]
) -> None:
    st.markdown("---")
    if isinstance(analysis, dict):
        with st.container():
            col_in1, col_in2 = st.columns([1, 1])
            matched_violations = analysis.get("matched_violations") or []
            with col_in1:
                violation_text = (
                    ", ".join(matched_violations)
                    if matched_violations
                    else "Quy tắc / Định nghĩa chung"
                )
                st.info(f"📌 **Hành vi nhận diện:** {violation_text}")

            with col_in2:
                is_penalty = bool(analysis.get("is_penalty"))
                intent_text = (
                    "Tra cứu chế tài xử phạt vi phạm hành chính (Nghị định"
                    " 168/2024/NĐ-CP)"
                    if is_penalty
                    else "Tra cứu quy định, nguyên tắc giao thông"
                )
                st.success(f"🎯 **Ý định tra cứu:** {intent_text}")

            if analysis.get("v6_mode"):
                caption = (
                    f"Pipeline V6: `{analysis['v6_mode']}` · Thời gian:"
                    f" `{analysis.get('v6_latency_ms', 0)} ms`"
                )
                if analysis.get("v6_fallback_note"):
                    caption += f" · *{analysis['v6_fallback_note']}*"
                st.caption(caption)

            if matched_violations and "đèn tín hiệu" in violation_text.lower():
                st.caption(
                    "💡 *Lưu ý pháp lý: Hành vi 'vượt đèn đỏ' được quy định"
                    " chuẩn hóa dưới tên gọi **'Không chấp hành hiệu lệnh của"
                    " đèn tín hiệu giao thông'** (Nghị định 168/2024/NĐ-CP).*"
                )

    st.subheader("📋 Kết quả tra cứu quy định pháp luật:")
    if not results:
        st.warning(
            "Không tìm thấy kết quả phù hợp với bộ lọc/truy vấn hiện tại. Vui"
            " lòng thử đổi bộ lọc hoặc diễn đạt khác."
        )
        return

    for rank, item in enumerate(results, start=1):
        citation = (
            item.get("citation_path")
            or item.get("article_title")
            or item.get("chunk_id")
            or item.get("record_id", "")
        )
        fine = item.get("fine_amount")
        vehicle_badge = f"**Đối tượng:** {item.get('vehicle_type') or 'Chung'}"

        expander_title = f"Top {rank} - {citation}"
        if fine:
            expander_title += f" [Phạt: {fine}]"
        elif item.get("vehicle_type"):
            expander_title += f" [{item.get('vehicle_type')}]"

        with st.expander(expander_title, expanded=(rank == 1)):
            law_title = _resolve_law_title(item)
            law_id = item.get("law_id") or item.get("document_id") or ""
            eff_date = item.get("effective_date") or ""
            meta_line = (
                f"**Văn bản áp dụng:** {law_title}"
                if law_title
                else "**Văn bản áp dụng:**"
            )
            if law_id:
                meta_line += f" (`{law_id}`)"
            if eff_date:
                meta_line += f" — Hiệu lực: `{eff_date}`"
            st.markdown(meta_line)

            cols_info = st.columns(3)
            cols_info[0].markdown(f"🏷️ {vehicle_badge}")
            if fine:
                cols_info[1].markdown(f"💵 **Khung tiền phạt:** `{fine}`")
            score_val = float(item.get("score", 0.0) or 0.0)
            cols_info[2].markdown(f"📊 **Điểm số (Score):** `{score_val:.4f}`")

            extra_scores = []
            for k_label, k_field in [
                ("Dense", "dense_score"),
                ("BM25", "bm25_score"),
                ("RRF", "rrf_score"),
                ("Rerank Logit", "reranker_logit"),
                ("V6 Gốc", "v6_raw_score"),
            ]:
                if item.get(k_field) is not None:
                    extra_scores.append(
                        f"{k_label}: `{float(item[k_field]):.4f}`"
                    )
            if extra_scores:
                st.caption("Chi tiết điểm: " + " | ".join(extra_scores))

            st.markdown("**Nội dung điều khoản chi tiết:**")
            body_text = (
                item.get("highlighted_text")
                or item.get("original_text")
                or item.get("chunk_text")
                or item.get("enriched_text")
                or ""
            )
            rendered_html = _render_body_html(str(body_text))
            st.markdown(
                f"""
                <div style="background-color: #f8f9fa; color: #212529; padding: 15px; border-radius: 8px; border-left: 5px solid #007bff; line-height: 1.6; font-size: 15px;">
                    {rendered_html}
                </div>
                """,
                unsafe_allow_html=True,
            )


def main():
    cfg = get_config()

    st.set_page_config(
        page_title="Tra cứu Pháp luật Giao thông VN",
        page_icon="⚖️",
        layout="wide",
    )

    @st.cache_resource(
        show_spinner="Đang khởi tạo Legal Domain Engine..."
    )
    def load_legal_retriever() -> Optional[LegalRetriever]:
        try:
            return LegalRetriever()
        except Exception:
            return None

    @st.cache_resource(
        show_spinner="Đang khởi tạo V6 Hybrid Engine..."
    )
    def load_v6_retriever() -> Optional[V6HybridRetriever]:
        try:
            return V6HybridRetriever()
        except Exception:
            return None

    with st.sidebar:
        st.header("⚙️ Cấu hình truy xuất")
        st.caption(f"Collection: `{cfg.collection_name}`")

        selected_mode = st.radio(
            "Chế độ tìm kiếm:",
            options=[
                "Legal Domain Engine (Mặc định)",
                "V6 Hybrid (BGE-M3 + BM25 + Rerank)",
            ],
            index=0,
        )

        v6_submode = "hybrid_rerank"
        v6_legal_boost = True
        if selected_mode.startswith("V6 Hybrid"):
            v6_mode_map = {
                "Hybrid RRF + Rerank (Tối ưu nhất)": "hybrid_rerank",
                "Hybrid RRF + SpeedRank": "hybrid",
                "Dense Only (BGE-M3)": "dense",
                "BM25 Only (V6)": "bm25",
            }
            v6_label = st.selectbox(
                "Pipeline V6:",
                options=list(v6_mode_map.keys()),
                index=0,
            )
            v6_submode = v6_mode_map[v6_label]
            v6_legal_boost = st.checkbox(
                "Ưu tiên ngữ cảnh xử phạt & phương tiện",
                value=True,
                help="Tự động đẩy điều khoản NĐ 168/2024 lên đầu khi câu hỏi mang ý định hỏi mức phạt.",
            )

        law_filter_options = {
            "Tất cả văn bản": None,
            "Luật Đường bộ (35/2024/QH15)": "35/2024/QH15",
            "Luật TT, ATGT đường bộ (36/2024/QH15)": "36/2024/QH15",
            "Nghị định 168/2024/NĐ-CP (Xử phạt)": "168/2024/NĐ-CP",
            "Nghị định 165/2024/NĐ-CP": "165/2024/NĐ-CP",
        }
        selected_law_label = st.selectbox(
            "Lọc theo văn bản quy phạm:",
            options=list(law_filter_options.keys()),
            index=0,
        )
        selected_law_id = law_filter_options[selected_law_label]

    st.title("⚖️ Hệ thống Tra cứu Ngữ nghĩa Pháp luật Giao thông Đường bộ")
    st.markdown("""
Hệ thống ứng dụng kiến trúc **Semantic Hybrid Search (Vector AI + BM25)** kết hợp **Bộ phân tích tri thức pháp lý (Legal Domain Engine)**
giúp tự động nối kết ngôn ngữ đời thường với các quy định pháp luật chính xác mới nhất (hiệu lực từ 2025).
""")

    st.markdown("**💡 Gợi ý câu hỏi phổ biến:**")
    col_s1, col_s2, col_s3, col_s4 = st.columns(4)

    suggested_query = None
    if col_s1.button("🚦 Vượt đèn đỏ bị phạt như nào"):
        suggested_query = "vượt đèn đỏ bị phạt như nào"
    if col_s2.button("🍺 Nồng độ cồn xe máy phạt bao nhiêu"):
        suggested_query = "uống rượu lái xe máy bị phạt bao nhiêu tiền"
    if col_s3.button("🚗 Chạy quá tốc độ ô tô bị phạt mấy tiền"):
        suggested_query = "chạy quá tốc độ ô tô bị phạt mấy tiền"
    if col_s4.button("📏 Tốc độ 60 km/h cách xe trước bao xa"):
        suggested_query = "Ở tốc độ đúng 60 km/h cần cách xe trước ít nhất bao nhiêu mét?"

    default_val = suggested_query if suggested_query else ""
    query = st.text_input(
        "Nhập câu hỏi tra cứu hoặc từ khóa hành vi vi phạm:",
        value=default_val,
        placeholder="Ví dụ: vượt đèn đỏ bị phạt như nào, không đội mũ bảo hiểm xe máy...",
    )

    col_ctrl1, col_ctrl2 = st.columns([2, 1])
    with col_ctrl1:
        vehicle_filter_options = {
            "Tất cả phương tiện": None,
            "🏍️ Xe mô tô, xe gắn máy": "xe_may",
            "🚗 Xe ô tô": "oto",
            "🚲 Xe đạp, xe thô sơ": "xe_dap",
            "🚜 Xe máy chuyên dùng": "chuyen_dung",
            "🚶 Người đi bộ": "di_bo",
        }
        selected_vehicle_label = st.selectbox(
            "Bộ lọc phương tiện (Tùy chọn):",
            options=list(vehicle_filter_options.keys()),
            index=0,
        )
        selected_vehicle_override = vehicle_filter_options[selected_vehicle_label]

    with col_ctrl2:
        top_k = st.slider(
            "Số lượng kết quả (Top K):", min_value=3, max_value=10, value=3
        )

    search_clicked = st.button(
        "🔍 Tra cứu quy định", type="primary", use_container_width=True
    )

    if search_clicked or query:
        if not query.strip():
            st.warning("Vui lòng nhập câu hỏi hoặc từ khóa trước khi tra cứu!")
            return

        clean_query = query.strip()
        with st.spinner("Đang phân tích ngữ nghĩa và truy xuất điều luật..."):
            if selected_mode.startswith("V6 Hybrid"):
                v6_retriever = load_v6_retriever()
                if v6_retriever is None:
                    st.error("Không thể khởi tạo `V6HybridRetriever`.")
                    return
                try:
                    analysis, results = v6_retriever.search(
                        query=clean_query,
                        top_k=top_k,
                        mode=v6_submode,
                        vehicle_override=selected_vehicle_override,
                        law_id_filter=selected_law_id,
                        legal_boost=v6_legal_boost,
                        prefer_conditions=True,
                    )
                except Exception as exc:
                    st.error(f"Lỗi truy xuất V6 Hybrid: {exc}")
                    return
            else:
                retriever = load_legal_retriever()
                if retriever is None:
                    st.error(
                        "Không thể khởi tạo Legal Domain Engine (kiểm tra khóa `qdrant_db`)."
                    )
                    return
                analysis, results = retriever.search(
                    query=clean_query,
                    top_k=top_k,
                    vehicle_override=selected_vehicle_override,
                )
                results = _filter_by_law_id(results, selected_law_id)[:top_k]

        _render_results(analysis, results)


if __name__ == "__main__":
    main()