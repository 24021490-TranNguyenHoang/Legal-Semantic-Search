"use strict";

const form = document.querySelector("#search-form");
const queryBox = document.querySelector("#query");
const results = document.querySelector("#results");
const notice = document.querySelector("#notice");
const preload = document.querySelector("#preload");
const submit = document.querySelector("#search-button");
const topK = document.querySelector("#top-k");
const conditions = document.querySelector("#prefer-conditions");
const conditionLabel = document.querySelector("#condition-label");
const preferHybrid = new URLSearchParams(location.search).get("mode") !== "bm25";
let userChoseMode = false;
let postRerankerConditions = false;
const labels = {bm25: "BM25 v6", dense: "Dense v6", hybrid: "Hybrid RRF", hybrid_rerank: "Hybrid + Reranker"};
const phases = {idle: "Chưa nạp", loading: "Đang nạp…", ready: "Sẵn sàng", error: "Lỗi backend", disabled: "Chưa bật"};
const formatTime = ms => ms < 1000 ? ms.toFixed(1) + " ms" : (ms / 1000).toFixed(2) + " s";
const conditionStates = {match: "Khớp điều kiện được kiểm", conflict: "Mâu thuẫn điều kiện", unknown: "Chưa đủ thông tin"};
const conditionReasons = {
  source_adverse_exception: "Nguồn quy định điều chỉnh khoảng cách trong điều kiện bất lợi đã nêu.",
  other_vehicle_class: "Căn cứ xử phạt cùng hành vi áp dụng cho loại xe khác.",
  same_vehicle_and_conduct: "Căn cứ xử phạt nêu đúng loại xe và hành vi.",
  source_vehicle_exception: "Căn cứ có ngoại lệ cho xe ưu tiên đang làm nhiệm vụ.",
  speed_outside_sourced_interval: "Tốc độ nằm ngoài khoảng của hàng bảng.",
  table_conditions_conflict: "Điều kiện được nêu khác điều kiện áp dụng của bảng.",
  no_unique_speed_in_kmh: "Chưa xác định được một tốc độ duy nhất theo km/h.",
  speed_and_table_conditions_match: "Khớp khoảng tốc độ và các điều kiện được nêu trong bảng.",
  speed_matches_conditions_unconfirmed: "Khớp khoảng tốc độ. Chưa đủ tình tiết để xác nhận các điều kiện của bảng.",
};

function updateConditionOption() {
  const selected = mode();
  conditions.disabled = selected !== "hybrid" && (selected !== "hybrid_rerank" || !postRerankerConditions);
  conditionLabel.textContent = selected === "hybrid"
    ? "Ưu tiên điều kiện khoảng cách sau RRF"
    : "Kiểm điều kiện có căn cứ sau Reranker (thử nghiệm)";
}

function node(tag, text, className) {
  const elem = document.createElement(tag);
  if (text) elem.textContent = text;
  if (className) elem.className = className;
  return elem;
}

function setNotice(text, error = false) {
  notice.hidden = !text;
  notice.dataset.tone = error ? "error" : "info";
  notice.textContent = text || "";
}

async function call(url, body) {
  const options = body === undefined ? {} : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)};
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail?.message || ("HTTP " + response.status));
  return data;
}

async function refreshStatus() {
  const data = await call("/api/status");
  postRerankerConditions = Boolean(data.post_cross_encoder_condition_policy);
  document.querySelector("#vector-backend").textContent =
    "BGE-M3 · " + (data.vector_backend === "qdrant" ? "Qdrant" : "cosine cục bộ");
  for (const [mode, entry] of Object.entries(data.modes)) {
    const elem = document.querySelector("#" + mode + "-status");
    form.querySelector(`input[name="mode"][value="${mode}"]`).disabled = entry.phase === "disabled";
    elem.dataset.phase = entry.phase;
    elem.textContent = phases[entry.phase] + (entry.load_ms == null ? "" : " · " + formatTime(entry.load_ms));
    elem.title = entry.message || "";
  }
  if (preferHybrid && !userChoseMode && data.modes.hybrid.phase === "ready") {
    form.querySelector('input[name=mode][value=hybrid]').checked = true;
  }
  updateConditionOption();
  return Object.values(data.modes).some(entry => entry.phase === "loading" || entry.phase === "idle");
}

function section(parent, title, render) {
  const details = node("details");
  details.append(node("summary", title));
  render(details);
  parent.append(details);
}

function textBlock(parent, text) {
  if (text) parent.append(node("p", text));
}

function tableFor(record) {
  const wrap = node("div", null, "table-wrap");
  const table = node("table");
  const groups = new Map();
  const columns = [...new Set(record.cells.map(cell => cell.column))].sort((a, b) => a - b);
  const firstDataRow = Math.min(...record.rows.map(row => row.row));
  for (const cell of record.cells) {
    if (!groups.has(cell.row)) groups.set(cell.row, new Map());
    groups.get(cell.row).set(cell.column, cell.text);
  }
  for (const [row, cells] of [...groups].sort(([a], [b]) => a - b)) {
    const tr = node("tr");
    for (const column of columns) {
      const cell = node(row < firstDataRow ? "th" : "td", cells.get(column));
      if (cell.tagName === "TH") cell.scope = "col";
      tr.append(cell);
    }
    table.append(tr);
  }
  wrap.append(table);
  return wrap;
}

function sourcesFor(detail) {
  const record = detail.record;
  const sources = [...detail.source_proofs];
  const required = detail.required_read;
  for (const read of [...required.unit_reads, ...required.supporting_records]) sources.push(...read.source_proofs);
  if (detail.record_type === "table-retrieval.v1") {
    sources.push(...(typeof record.source_proof === "string" ? JSON.parse(record.source_proof) : record.source_proof));
  }
  return sources;
}

function drawDetail(target, envelope) {
  target.replaceChildren();
  const detail = envelope.dataset_response;
  const record = detail.record;
  target.append(node("div", detail.record_id, "result-meta"));
  target.append(node("h4", "Nguyên văn"));
  if (detail.record_type === "table-retrieval.v1") {
    target.append(tableFor(record));
    target.append(node("h4", "Điều kiện trong nguồn"));
    textBlock(target, record.source_original);
  } else {
    textBlock(target, record.text_original);
  }
  section(target, "Ngữ cảnh", place => {
    const contexts = detail.contexts.length ? detail.contexts : (record.contexts || []);
    if (!contexts.length) textBlock(place, "Không có mục ngữ cảnh riêng.");
    for (const ctx of contexts) textBlock(place, ctx.text_original);
  });
  const {unit_reads, supporting_records} = detail.required_read;
  section(target, "Bắt buộc đọc kèm · " + unit_reads.length + " mục, " + supporting_records.length + " biểu mẫu", place => {
    if (!unit_reads.length && !supporting_records.length) textBlock(place, "Không có mục đọc kèm riêng.");
    for (const entry of unit_reads) {
      const unit = entry.unit;
      place.append(node("h4", unit.citation_path || unit.canonical_path || entry.unit_id));
      textBlock(place, unit.title);
      textBlock(place, unit.text_original);
    }
    for (const entry of supporting_records) {
      place.append(node("h4", entry.record.citation_path || "Biểu mẫu " + entry.record_id));
      textBlock(place, entry.record.text_original);
    }
  });
  section(target, "Nguồn và vị trí", place => {
    const sources = sourcesFor(detail);
    const names = new Set();
    for (const proof of sources) {
      const source = proof.original_locator || proof;
      const path = source.raw_ref || source.raw_file_ref;
      const loc = source.locator || {};
      const page = loc.page_start || loc.page;
      if (path) {
        const title = path.split("/").pop();
        let where = "";
        if (page) where = " · PDF trang " + page + (loc.page_end && loc.page_end !== page ? "–" + loc.page_end : "");
        else if (loc.paragraph_index != null) where = " · Đoạn DOCX " + loc.paragraph_index;
        names.add(title + where);
      }
    }
    for (const name of names) textBlock(place, name);
    place.append(node("pre", JSON.stringify(sources, null, 2)));
    const link = node("a", "Tải hồ sơ căn cứ JSON");
    link.download = detail.record_id + ".json";
    link.href = "/api/records/" + encodeURIComponent(detail.record_id);
    place.append(link);
  });
}

function drawResults(data) {
  results.replaceChildren();
  if (!data.results.length) {
    setNotice(data.message || "Không tìm thấy căn cứ phù hợp trong bộ dữ liệu thử nghiệm.");
    return;
  }
  results.append(node("h2", "Kết quả tra cứu"),
    node("p", labels[data.mode] + (data.ranking?.policy ? " · ưu tiên điều kiện" : "") +
      " · " + data.results.length + " kết quả · " + formatTime(data.search_ms), "result-meta"));
  for (const hit of data.results) {
    const card = node("article", null, "card result");
    const id = hit.record_id;
    card.append(node("p", "Hạng " + hit.rank + " · " + hit.law_id, "result-meta"));
    card.append(node("h3", hit.citation_path));
    const check = hit.condition_check;
    if (check && (check.evidence.length || hit.rank === 1)) {
      const reason = conditionReasons[check.reason] || "Chưa có phép đối chiếu phù hợp cho căn cứ này.";
      const rankChange = hit.rank_before_conditions !== hit.rank ? " Hạng trước kiểm: " + hit.rank_before_conditions + "." : "";
      card.append(node("p", conditionStates[check.status] + ". " + reason + rankChange, "result-meta"));
    }
    const open = node("button", "Đọc căn cứ");
    open.type = "button";
    open.setAttribute("aria-expanded", "false");
    const detail = node("div", null, "detail");
    detail.hidden = true;
    let content;
    open.onclick = async () => {
      detail.hidden = !detail.hidden;
      open.textContent = detail.hidden ? "Đọc căn cứ" : "Thu gọn";
      open.setAttribute("aria-expanded", String(!detail.hidden));
      if (detail.hidden || content) return;
      open.disabled = true;
      detail.textContent = "Đang đọc căn cứ…";
      try {
        content = await call("/api/records/" + encodeURIComponent(id));
        drawDetail(detail, content);
      } catch (err) {
        detail.textContent = err.message;
      } finally {
        open.disabled = false;
      }
    };
    card.append(open, detail);
    results.append(card);
  }
}

function mode() {
  return form.querySelector("input[name=mode]:checked").value;
}

async function run(action) {
  userChoseMode = true;
  submit.disabled = preload.disabled = true;
  results.setAttribute("aria-busy", "true");
  setNotice(action === "load" ? "Đang xác thực gói và nạp chế độ…" : "Đang xử lý câu hỏi…");
  const timer = setInterval(() => refreshStatus().catch(() => {}), 700);
  try {
    const selected = mode();
    if (action === "load") {
      await call("/api/load/" + selected, {});
      setNotice(labels[selected] + " đã sẵn sàng.");
    } else {
      results.replaceChildren();
      const data = await call("/api/search", {mode: selected, query: queryBox.value, top_k: Number(topK.value),
        prefer_conditions: !conditions.disabled && conditions.checked});
      setNotice("");
      drawResults(data);
    }
  } catch (err) {
    setNotice(err.message, true);
  } finally {
    clearInterval(timer);
    await refreshStatus().catch(() => {});
    submit.disabled = preload.disabled = false;
    results.setAttribute("aria-busy", "false");
  }
}

for (const button of document.querySelectorAll("[data-query]")) {
  button.addEventListener("click", () => { queryBox.value = button.dataset.query; queryBox.focus(); });
}
form.addEventListener("submit", event => { event.preventDefault(); run("search"); });
form.addEventListener("change", event => {
  if (event.target.name !== "mode") return;
  userChoseMode = true;
  conditions.checked = false;
  updateConditionOption();
});
preload.addEventListener("click", () => run("load"));
performance.mark("demo-form-script-ready");
async function pollStartup() {
  try {
    if (await refreshStatus()) setTimeout(pollStartup, 1500);
  } catch (err) {
    setNotice(err.message, true);
  }
}
pollStartup();
