// Semua endpoint same-origin (/api/...), karena halaman ini dilayani oleh FastAPI yang sama.
const $ = (id) => document.getElementById(id);
const HERO = document.getElementById("hero");   // simpan referensi, karena elemen dilepas saat thread dirender ulang

const state = {
  docs: [],
  selected: new Set(),
  status: { models: { ready: false, message: "Memuat model...", error: null }, index: { chunks: 0, doc_ids: [] }, busy: false },
  thread: [],          // pesan yang sedang tampil
  streaming: false,
  activeId: null,
  knownDocIds: new Set(),
};
let pollTimer = null, toastTimer = null, historyTimer = null;

// ------------------------------------------------------------------ util
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

function toast(msg, type = "ok") {
  const el = $("toast");
  el.textContent = msg; el.className = "toast show " + type;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.className = "toast " + type), 4200);
}

async function api(url, options) {
  const res = await fetch(url, options);
  let data = null;
  try { data = await res.json(); } catch (_) {}
  if (!res.ok) {
    const d = data && data.detail;
    throw new Error(typeof d === "string" ? d : Array.isArray(d) ? d.map((x) => x.msg).join("; ") : `Kesalahan (${res.status})`);
  }
  return data;
}

function fmtDate(iso) {
  const d = new Date(iso);
  return isNaN(d) ? "" : d.toLocaleString("id-ID", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}
const fmtSize = (n) => (n >= 1000 ? `${(n / 1000).toFixed(0)} rb karakter` : `${n} karakter`);

function renderMarkdown(text) {
  const lines = esc(text).split(/\r?\n/);
  let html = "", list = null;
  const close = () => { if (list) { html += `</${list}>`; list = null; } };
  const inline = (s) => s
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*(?!\s)([^*]+?)\*/g, "$1<em>$2</em>");
  for (const raw of lines) {
    const line = raw.trim();
    let m;
    if (!line) { close(); continue; }
    if ((m = line.match(/^#{1,4}\s+(.*)$/))) { close(); html += `<h4>${inline(m[1])}</h4>`; }
    else if ((m = line.match(/^[-*•]\s+(.*)$/))) { if (list !== "ul") { close(); html += "<ul>"; list = "ul"; } html += `<li>${inline(m[1])}</li>`; }
    else if ((m = line.match(/^\d+[.)]\s+(.*)$/))) { if (list !== "ol") { close(); html += "<ol>"; list = "ol"; } html += `<li>${inline(m[1])}</li>`; }
    else { close(); html += `<p>${inline(line)}</p>`; }
  }
  close();
  return html;
}

// ------------------------------------------------------------------ sidebar & tab
document.querySelectorAll(".tab").forEach((t) =>
  t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
    $("panel-docs").hidden = t.dataset.tab !== "docs";
    $("panel-history").hidden = t.dataset.tab !== "history";
  }));
const openSidebar = () => { $("sidebar").classList.add("open"); $("backdrop").hidden = false; };
const closeSidebar = () => { $("sidebar").classList.remove("open"); $("backdrop").hidden = true; };
$("menuBtn").addEventListener("click", openSidebar);
$("backdrop").addEventListener("click", closeSidebar);

// ------------------------------------------------------------------ status
async function refreshStatus() {
  const wasBusy = state.status.busy;
  try {
    state.status = await api("/api/status");
  } catch (_) { return; }
  renderStatus();
  const s = state.status;
  const needPoll = !s.models.ready && !s.models.error || s.index.running || s.busy;
  if (state.status.busy && !state.streaming) $("scopeInfo").textContent = "Analisis berjalan. Hasil akan tersimpan di Riwayat.";
  if (wasBusy && !s.busy && !state.streaming) loadHistory();
  clearTimeout(pollTimer);
  if (needPoll) pollTimer = setTimeout(refreshStatus, 1200);
}

function renderStatus() {
  const { models, index } = state.status;

  const pill = $("modelPill");
  pill.className = "status-pill " + (models.ready ? "ready" : models.error ? "error" : "");
  $("modelText").textContent = models.error ? "Model gagal dimuat" : models.message;
  pill.title = models.error || "";

  const badge = $("indexBadge"), info = $("indexInfo"), btn = $("indexBtn");
  const nDocs = state.docs.length;
  $("indexBarWrap").hidden = !index.running;
  $("indexBar").style.width = `${Math.round((index.progress || 0) * 100)}%`;

  if (index.running) {
    badge.className = "badge run"; badge.textContent = "Membangun...";
    info.textContent = index.message; btn.disabled = true; btn.textContent = "Sedang berjalan...";
  } else if (index.chunks === 0) {
    badge.className = "badge gray"; badge.textContent = "Belum dibangun";
    info.textContent = nDocs ? "Dokumen siap diindeks." : "Unggah dokumen lalu bangun index.";
    btn.disabled = !nDocs || !models.ready; btn.textContent = "Bangun Index";
  } else if (index.stale) {
    const parts = [];
    if (index.pending) parts.push(`${index.pending} dokumen baru`);
    if (index.removed) parts.push(`${index.removed} dokumen dihapus`);
    badge.className = "badge warn"; badge.textContent = "Perlu diperbarui";
    info.textContent = parts.join(", ") + ". Hanya dokumen baru yang diproses ulang.";
    btn.disabled = !models.ready; btn.textContent = "Perbarui Index";
  } else {
    badge.className = "badge ok"; badge.textContent = "Terbaru";
    info.textContent = `${index.chunks} chunk dari ${index.docs_indexed} dokumen.`;
    btn.disabled = true; btn.textContent = "Index sudah terbaru";
  }
  if (index.error) info.textContent = "Gagal: " + index.error;

  renderDocs();
  renderSteps();
  renderComposer();
}

function renderSteps() {
  const hasDocs = state.docs.length > 0, hasIdx = state.status.index.chunks > 0;
  HERO.querySelector("#step1").className = "step-card " + (hasDocs ? "done" : "now");
  HERO.querySelector("#step2").className = "step-card " + (hasIdx ? "done" : hasDocs ? "now" : "");
  HERO.querySelector("#step3").className = "step-card " + (hasIdx ? "now" : "");
}

$("indexBtn").addEventListener("click", async () => {
  try {
    await api("/api/index", { method: "POST" });
    state.status.index.running = true;
    refreshStatus();
  } catch (e) { toast(e.message, "err"); }
});

// ------------------------------------------------------------------ dokumen
async function loadDocs() {
  state.docs = await api("/api/documents");
  const ids = new Set(state.docs.map((d) => d.id));
  state.docs.forEach((d) => { if (!state.knownDocIds.has(d.id)) state.selected.add(d.id); });   // dokumen baru otomatis terpilih
  [...state.selected].forEach((id) => { if (!ids.has(id)) state.selected.delete(id); });
  state.knownDocIds = ids;
  $("docCount").textContent = state.docs.length;
  renderDocs();
}

function renderDocs() {
  const list = $("docList");
  const indexed = new Set(state.status.index.doc_ids || []);
  list.innerHTML = "";
  state.docs.forEach((d) => {
    const li = document.createElement("li");
    const on = state.selected.has(d.id);
    li.className = "doc" + (on ? "" : " off");
    li.innerHTML = `
      <input type="checkbox" ${on ? "checked" : ""} aria-label="Pilih ${esc(d.filename)}" />
      <div class="doc-body">
        <div class="doc-name" title="${esc(d.filename)}">${esc(d.filename)}</div>
        <div class="doc-meta"><span>${d.num_pages || "?"} hlm • ${fmtSize(d.num_chars)}</span>
          <span class="tag ${indexed.has(d.id) ? "ok" : "new"}">${indexed.has(d.id) ? "terindeks" : "baru"}</span></div>
      </div>
      <button class="x-btn" title="Hapus dokumen">&times;</button>`;
    li.querySelector("input").addEventListener("change", (e) => {
      e.target.checked ? state.selected.add(d.id) : state.selected.delete(d.id);
      renderDocs(); renderComposer();
    });
    li.querySelector(".x-btn").addEventListener("click", () => removeDoc(d));
    list.appendChild(li);
  });
  $("docEmpty").hidden = state.docs.length > 0;
  $("selectAll").checked = state.docs.length > 0 && state.selected.size === state.docs.length;
  $("selectedInfo").textContent = state.docs.length ? `${state.selected.size}/${state.docs.length} dipilih` : "";
}

$("selectAll").addEventListener("change", (e) => {
  state.selected = new Set(e.target.checked ? state.docs.map((d) => d.id) : []);
  renderDocs(); renderComposer();
});

async function removeDoc(d) {
  if (!confirm(`Hapus "${d.filename}"?`)) return;
  try {
    await api(`/api/documents/${d.id}`, { method: "DELETE" });
    toast("Dokumen dihapus.");
    await loadDocs(); await refreshStatus();
  } catch (e) { toast(e.message, "err"); }
}

async function uploadFiles(fileList) {
  const files = Array.from(fileList);
  if (!files.length) return;
  const box = $("uploadInfo");
  box.hidden = false; box.textContent = `Mengunggah dan membaca ${files.length} berkas...`;
  const fd = new FormData();
  files.forEach((f) => fd.append("files", f));
  try {
    const { results } = await api("/api/documents", { method: "POST", body: fd });
    const ok = results.filter((r) => r.ok).length;
    const bad = results.filter((r) => !r.ok);
    box.innerHTML = `<div class="good">${ok} berkas berhasil.</div>` +
      bad.map((r) => `<div class="bad">${esc(r.filename)}: ${esc(r.error)}</div>`).join("");
    if (ok) toast(`${ok} dokumen ditambahkan. Perbarui index.`);
    setTimeout(() => { if (!bad.length) box.hidden = true; }, 3500);
  } catch (e) { box.hidden = true; toast(e.message, "err"); }
  $("fileInput").value = "";
  await loadDocs(); await refreshStatus();
}
$("fileInput").addEventListener("change", (e) => uploadFiles(e.target.files));
const dz = $("dropzone");
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => uploadFiles(e.dataTransfer.files));

// ------------------------------------------------------------------ composer
const input = $("queryInput");
function activeScope() {
  const indexed = new Set(state.status.index.doc_ids || []);
  return [...state.selected].filter((id) => indexed.has(id));
}
function renderComposer() {
  const { models, index } = state.status;
  const scope = activeScope();
  $("scopeInfo").textContent = index.chunks ? `${scope.length} dokumen akan dianalisis` : "";
  $("sendBtn").disabled = state.streaming || state.status.busy || !models.ready || !index.chunks || !scope.length || !input.value.trim();
  $("sendBtn").hidden = state.streaming || state.status.busy;
  $("stopBtn").hidden = !state.streaming && !state.status.busy;
  input.disabled = false;
}
input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 180) + "px";
  renderComposer();
});
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (!$("sendBtn").disabled) send(); }
});
document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => {
  input.value = c.dataset.q; input.dispatchEvent(new Event("input")); input.focus();
}));
$("settingsBtn").addEventListener("click", () => ($("settings").hidden = !$("settings").hidden));
$("sendBtn").addEventListener("click", send);
$("stopBtn").addEventListener("click", () => fetch("/api/analyze/stop", { method: "POST" }));
$("newBtn").addEventListener("click", () => {
  if (state.streaming) return toast("Tunggu analisis selesai atau tekan Berhenti.", "err");
  state.thread = []; state.activeId = null; renderThread(); markActive(); closeSidebar(); input.focus();
});

// ------------------------------------------------------------------ thread
function atBottom() { const t = $("thread"); return t.scrollHeight - t.scrollTop - t.clientHeight < 80; }
function scrollDown() { const t = $("thread"); t.style.scrollBehavior = "auto"; t.scrollTop = t.scrollHeight; t.style.scrollBehavior = ""; }

function renderThread() {
  const th = $("thread");
  th.innerHTML = "";
  if (!state.thread.length) { th.appendChild(HERO); return; }
  state.thread.forEach((m) => th.appendChild(buildMsg(m)));
}

function stageText(m) {
  if (m.progressMessage) return m.progressMessage;
  return m.stage === "retrieval" ? "Mencari bagian relevan (BM25 + dense + RRF)..." : "Menyusun jawaban...";
}

function buildMsg(m) {
  const root = document.createElement("div");
  root.className = "msg";
  root.innerHTML = `
    <div class="q"></div>
    <div class="q-meta"></div>
    <div class="a">
      <div class="stage"><div class="spinner"></div><span></span></div>
      <div class="answer"></div>
      <div class="notes"></div>
      <details class="sources" hidden><summary></summary><ul class="src-list"></ul></details>
      <div class="a-foot" hidden>
        <button class="btn ghost sm" data-act="copy">Salin</button>
        <button class="btn ghost sm" data-act="md">Unduh .md</button>
        <span class="muted small meta"></span>
      </div>
    </div>`;
  m._root = root;
  root.querySelector(".q").textContent = m.query;
  root.querySelector('[data-act="copy"]').addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(m.answer); toast("Jawaban disalin."); } catch (_) { toast("Gagal menyalin.", "err"); }
  });
  root.querySelector('[data-act="md"]').addEventListener("click", () => exportMd(m));
  updateMsg(m);
  return root;
}

function updateMsg(m) {
  const r = m._root; if (!r) return;
  const live = m.stage === "retrieval" || m.stage === "generation";
  r.querySelector(".q-meta").textContent = [m.scope ? `${m.scope} dokumen` : "", m.created_at ? fmtDate(m.created_at) : ""].filter(Boolean).join(" • ");
  const st = r.querySelector(".stage");
  st.hidden = !live;
  if (live) st.querySelector("span").textContent = stageText(m);
  const ans = r.querySelector(".answer");
  ans.innerHTML = renderMarkdown(m.answer || "");
  ans.classList.toggle("cursor", m.stage === "generation");

  const notes = r.querySelector(".notes"); notes.innerHTML = "";
  if (m.stage === "stopped") notes.innerHTML = `<div class="note warn">Dihentikan sebelum selesai.</div>`;
  if (m.stage === "length") notes.innerHTML = `<div class="note warn">Batas token tercapai. Sebagian jawaban mungkin terpotong. Naikkan batas token di Pengaturan untuk mengulang.</div>`;
  if (m.stage === "error") notes.innerHTML = `<div class="note err">${esc(m.error || "Terjadi kesalahan.")}</div>`;

  const det = r.querySelector(".sources");
  if (m.sources && m.sources.length) {
    det.hidden = false;
    det.querySelector("summary").textContent = `Sumber (${m.sources.length} bagian dari ${new Set(m.sources.map((s) => s.filename)).size} jurnal)`;
    det.querySelector(".src-list").innerHTML = m.sources.map((s) => `
      <li><details class="src"><summary>
        <span class="src-name">${esc(s.filename)}</span>
        <span class="muted small">bagian ${s.chunk_index}</span>
        <span class="rank" title="Peringkat BM25">BM25 ${s.lex_rank ? "#" + s.lex_rank : "–"}</span>
        <span class="rank" title="Peringkat dense (embedding)">Dense ${s.sem_rank ? "#" + s.sem_rank : "–"}</span>
        <span class="rank" title="Skor RRF">RRF ${Number(s.rrf_score).toFixed(4)}</span>
        ${s.rerank_score != null ? `<span class="rank" title="Skor reranker (cross-encoder)">Rerank ${Number(s.rerank_score).toFixed(3)}</span>` : ""}
      </summary>${s.conclusion_text ? `<div class="src-text"><b>Kesimpulan, halaman PDF ${esc(s.conclusion_page)}</b><br>${esc(s.conclusion_text)}</div>` : ""}
      <div class="src-text">${s.snippet ? esc(s.snippet) : "(cuplikan tidak tersedia)"}</div></details></li>`).join("");
  }
  const foot = r.querySelector(".a-foot");
  foot.hidden = live;
  foot.querySelector(".meta").textContent = [
    m.stage === "done" ? "Selesai" : "", m.elapsed != null ? `${m.elapsed} detik` : "",
  ].filter(Boolean).join(" • ");
}

function exportMd(m) {
  const md = [`# Hasil Analisis`, ``, `**Waktu:** ${m.created_at || ""}`, `**Instruksi:** ${m.query}`, ``, `## Jawaban`, ``, m.answer, ``, `## Sumber`, ``,
    ...(m.sources || []).map((s, i) => `${i + 1}. ${s.filename} (bagian ${s.chunk_index}, BM25 ${s.lex_rank || "-"}, Dense ${s.sem_rank || "-"}, RRF ${Number(s.rrf_score).toFixed(4)}${s.rerank_score != null ? ", Rerank " + Number(s.rerank_score).toFixed(3) : ""})`), ``].join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], { type: "text/markdown;charset=utf-8" }));
  a.download = `analisis_${m.id || Date.now()}.md`; a.click(); URL.revokeObjectURL(a.href);
}

// ------------------------------------------------------------------ kirim + streaming (SSE)
function parseEvent(raw) {
  let event = "message", data = "";
  raw.split("\n").forEach((l) => {
    if (l.startsWith("event:")) event = l.slice(6).trim();
    else if (l.startsWith("data:")) data += l.slice(5).trim();
  });
  try { return { event, data: JSON.parse(data) }; } catch (_) { return { event, data: null }; }
}

async function send() {
  const query = input.value.trim();
  const scope = activeScope();
  if (!query || !scope.length || state.streaming) return;

  const m = { query, answer: "", sources: [], stage: "retrieval", scope: scope.length, created_at: new Date().toISOString() };
  state.thread = [m]; state.activeId = null; state.streaming = true;
  renderThread(); markActive(); renderComposer();
  input.value = ""; input.style.height = "auto";

  const body = {
    query, doc_ids: scope,
    paper_review: query === $("paperReview").dataset.q,
    top_k: +$("setTopK").value || 10,
    max_per_doc: $("setBalance").checked ? 3 : 0,
    max_new_tokens: +$("setTokens").value || 900,
  };

  try {
    const res = await fetch("/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!res.ok) {
      let d = null; try { d = (await res.json()).detail; } catch (_) {}
      throw new Error(typeof d === "string" ? d : `Kesalahan (${res.status})`);
    }
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "", raf = null;
    const paint = () => { raf = null; const bottom = atBottom(); updateMsg(m); if (bottom) scrollDown(); };

    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const ev = parseEvent(buf.slice(0, i)); buf = buf.slice(i + 2);
        if (!ev.data) continue;
        if (ev.event === "status") { m.stage = ev.data.stage; m.progressMessage = ev.data.message; }
        else if (ev.event === "sources") m.sources = ev.data;
        else if (ev.event === "token") m.answer += ev.data.t;
        else if (ev.event === "error") { m.stage = "error"; m.error = ev.data.message; }
        else if (ev.event === "done") { m.id = ev.data.id; m.elapsed = ev.data.elapsed; if (m.stage !== "error") m.stage = ev.data.status; state.activeId = m.id; }
        if (!raf) raf = requestAnimationFrame(paint);
      }
    }
    updateMsg(m);
  } catch (e) {
    m.stage = "error"; m.error = e.message; updateMsg(m);
  } finally {
    state.streaming = false;
    if (m.stage === "retrieval" || m.stage === "generation") {
      m.stage = "error"; m.error = "Koneksi terputus. Periksa Riwayat setelah analisis selesai.";
    }
    updateMsg(m); renderComposer();
    loadHistory(); refreshStatus();
  }
}

// ------------------------------------------------------------------ riwayat
async function loadHistory() {
  const q = $("historySearch").value.trim();
  let items = [];
  try { items = await api("/api/analyses" + (q ? `?q=${encodeURIComponent(q)}` : "")); } catch (_) { return; }
  const list = $("historyList");
  list.innerHTML = "";
  items.forEach((it) => {
    const li = document.createElement("li");
    li.className = "hist"; li.dataset.id = it.id;
    const statusLabel = { stopped: "dihentikan", length: "batas token", error: "gagal" }[it.status];
    li.innerHTML = `<div class="hist-q">${esc(it.query)}</div>
      <div class="hist-m">${fmtDate(it.created_at)} • ${it.num_sources} sumber${statusLabel ? " • " + statusLabel : ""}</div>
      <button class="x-btn" title="Hapus">&times;</button>`;
    li.addEventListener("click", () => openHistory(it.id));
    li.querySelector(".x-btn").addEventListener("click", (e) => { e.stopPropagation(); delHistory(it.id); });
    list.appendChild(li);
  });
  $("historyEmpty").hidden = items.length > 0;
  $("historyEmpty").textContent = q ? "Tidak ada hasil pencarian." : "Belum ada riwayat analisis.";
  if (!q) $("historyCount").textContent = items.length;
  markActive();
}
function markActive() {
  document.querySelectorAll(".hist").forEach((el) => el.classList.toggle("active", el.dataset.id === state.activeId));
}
$("historySearch").addEventListener("input", () => { clearTimeout(historyTimer); historyTimer = setTimeout(loadHistory, 250); });

async function openHistory(id) {
  if (state.streaming) return toast("Tunggu analisis selesai atau tekan Berhenti.", "err");
  try {
    const a = await api(`/api/analyses/${id}`);
    state.thread = [{ id: a.id, query: a.query, answer: a.answer, sources: a.sources, stage: a.status === "error" ? "error" : a.status,
      elapsed: a.elapsed, created_at: a.created_at, scope: (a.doc_ids || []).length }];
    state.activeId = id; renderThread(); markActive(); closeSidebar();
    $("thread").scrollTop = 0;
  } catch (e) { toast(e.message, "err"); }
}
async function delHistory(id) {
  if (!confirm("Hapus riwayat ini?")) return;
  try {
    await api(`/api/analyses/${id}`, { method: "DELETE" });
    if (state.activeId === id) { state.thread = []; state.activeId = null; renderThread(); }
    loadHistory();
  } catch (e) { toast(e.message, "err"); }
}

// ------------------------------------------------------------------ init
(async function init() {
  renderThread();
  try { await loadDocs(); } catch (e) { toast("Gagal memuat dokumen: " + e.message, "err"); }
  await refreshStatus();
  loadHistory();
  renderComposer();
})();
