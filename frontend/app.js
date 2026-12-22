/* KLH Academic Rules Assistant - Frontend Logic */

const NOT_AVAILABLE_EXACT =
  "The requested information is not available in the provided document.";

const state = {
  selectedFile: null,
  isIngesting: false,
  isAsking: false,
  clearConfirmTimer: null,
  clearConfirmArmed: false,
  progressTimer: null,
  lastMongoStatus: null,
};

// DOM refs
const el = {
  sidebar: document.getElementById("sidebar"),
  sidebarToggleBtn: document.getElementById("sidebarToggleBtn"),
  sidebarBackdrop: document.getElementById("sidebarBackdrop"),
  activeDocText: document.getElementById("activeDocText"),
  mongoStatusBadge: document.getElementById("mongoStatusBadge"),
  mongoStatusText: document.getElementById("mongoStatusText"),
  llmBadgeText: document.getElementById("llmBadgeText"),

  dropzone: document.getElementById("dropzone"),
  pdfInput: document.getElementById("pdfInput"),
  selectedFileBar: document.getElementById("selectedFileBar"),
  selectedFileName: document.getElementById("selectedFileName"),
  selectedFileSize: document.getElementById("selectedFileSize"),
  removeFileBtn: document.getElementById("removeFileBtn"),
  replaceExistingChk: document.getElementById("replaceExistingChk"),
  ingestBtn: document.getElementById("ingestBtn"),

  ingestProgressBox: document.getElementById("ingestProgressBox"),
  ingestStageLabel: document.getElementById("ingestStageLabel"),
  ingestPercentLabel: document.getElementById("ingestPercentLabel"),
  ingestProgressFill: document.getElementById("ingestProgressFill"),
  ingestMessage: document.getElementById("ingestMessage"),
  ingestAlert: document.getElementById("ingestAlert"),

  statPages: document.getElementById("statPages"),
  statChunks: document.getElementById("statChunks"),
  statTables: document.getElementById("statTables"),
  statText: document.getElementById("statText"),
  clearChunksBtn: document.getElementById("clearChunksBtn"),
  collectionFootnote: document.getElementById("collectionFootnote"),

  docFilterSection: document.getElementById("docFilterSection"),
  docFilterSelect: document.getElementById("docFilterSelect"),
  evalQuestionsList: document.getElementById("evalQuestionsList"),

  chatMessages: document.getElementById("chatMessages"),
  welcomeState: document.getElementById("welcomeState"),
  chatForm: document.getElementById("chatForm"),
  questionInput: document.getElementById("questionInput"),
  sendBtn: document.getElementById("sendBtn"),
  clearChatBtn: document.getElementById("clearChatBtn"),
};

// ---------------------------------------------------------------------------
// Utility & Safe Markdown Renderer
// ---------------------------------------------------------------------------

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const i = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  return `${(bytes / Math.pow(1024, i)).toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}

function renderInlineMarkdown(text) {
  let out = escapeHtml(text);

  // Inline code
  out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
  // Bold
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  // Italic
  out = out.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  // Highlight explicit (Section: ..., Page X) and (Section: ..., PDF Page X, Printed Page Y) citations nicely
  out = out.replace(
    /\(\s*(Section:\s*[^()]+?,?\s*(?:PDF\s+)?Pages?\s*[\d,\s\-–]+(?:,\s*Printed\s+Pages?\s*[\d,\s\-–]+)?)\s*\)/gi,
    '<span class="citation-chip">$1</span>'
  );
  return out;
}

function parseTableCells(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
  // Split on unescaped pipes
  const cells = [];
  let cur = "";
  for (let i = 0; i < trimmed.length; i++) {
    if (trimmed[i] === "\\" && trimmed[i + 1] === "|") {
      cur += "|";
      i++;
    } else if (trimmed[i] === "|") {
      cells.push(cur.trim());
      cur = "";
    } else {
      cur += trimmed[i];
    }
  }
  cells.push(cur.trim());
  return cells;
}

function isTableSeparator(line) {
  const t = line.trim();
  return /^\|?[\s:\-|]+\|?$/.test(t) && t.includes("-") && t.includes("|");
}

function renderMarkdown(md) {
  const lines = String(md ?? "").replace(/\r\n/g, "\n").split("\n");
  const html = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Markdown table block
    if (
      trimmed.includes("|") &&
      i + 1 < lines.length &&
      isTableSeparator(lines[i + 1])
    ) {
      const headers = parseTableCells(line);
      i += 2; // skip header & separator
      const rows = [];
      while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim() !== "") {
        rows.push(parseTableCells(lines[i]));
        i++;
      }
      let tbl = '<div class="table-scroll"><table class="md-table"><thead><tr>';
      for (const h of headers) {
        tbl += `<th>${renderInlineMarkdown(h)}</th>`;
      }
      tbl += "</tr></thead><tbody>";
      for (const r of rows) {
        tbl += "<tr>";
        for (let c = 0; c < headers.length; c++) {
          tbl += `<td>${renderInlineMarkdown(r[c] ?? "")}</td>`;
        }
        tbl += "</tr>";
      }
      tbl += "</tbody></table></div>";
      html.push(tbl);
      continue;
    }

    // Headings
    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length >= 3 ? "h4" : "h3";
      html.push(`<${level}>${renderInlineMarkdown(headingMatch[2])}</${level}>`);
      i++;
      continue;
    }

    // Unordered list
    if (/^[-*•]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*•]\s+/, ""));
        i++;
      }
      html.push(
        "<ul>" + items.map((it) => `<li>${renderInlineMarkdown(it)}</li>`).join("") + "</ul>"
      );
      continue;
    }

    // Ordered list
    if (/^\d+\.\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ""));
        i++;
      }
      html.push(
        "<ol>" + items.map((it) => `<li>${renderInlineMarkdown(it)}</li>`).join("") + "</ol>"
      );
      continue;
    }

    // Paragraph (combine contiguous normal lines)
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !/^[-*•]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim()) &&
      !/^#{1,4}\s+/.test(lines[i].trim()) &&
      !(lines[i].trim().includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
    ) {
      paraLines.push(lines[i].trim());
      i++;
    }
    html.push(`<p>${renderInlineMarkdown(paraLines.join(" "))}</p>`);
  }

  return html.join("\n");
}

function showAlert(message, type = "success") {
  el.ingestAlert.textContent = message;
  el.ingestAlert.className = `inline-alert ${type}`;
  el.ingestAlert.classList.remove("hidden");
}

function hideAlert() {
  el.ingestAlert.classList.add("hidden");
}

function scrollChatToBottom() {
  requestAnimationFrame(() => {
    el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
  });
}

// ---------------------------------------------------------------------------
// Backend Status & Progress Polling
// ---------------------------------------------------------------------------

function updateProgressUI(progress) {
  if (!progress) return;
  const { stage, message, pages_processed, total_pages, chunks_stored, chunks_created } = progress;

  let pct = 5;
  let label = "Preparing...";
  if (stage === "extracting") {
    label = "Extracting text & tables";
    pct = total_pages > 0 ? Math.max(8, Math.round((pages_processed / total_pages) * 50)) : 12;
  } else if (stage === "embedding") {
    label = "Generating embeddings";
    pct = 68;
  } else if (stage === "storing") {
    label = "Storing in MongoDB";
    pct = chunks_created > 0 ? Math.min(98, 76 + Math.round((chunks_stored / chunks_created) * 22)) : 82;
  } else if (stage === "done") {
    label = "Complete";
    pct = 100;
  } else if (stage === "error") {
    label = "Failed";
    pct = 100;
  }

  el.ingestStageLabel.textContent = label;
  el.ingestPercentLabel.textContent = `${pct}%`;
  el.ingestProgressFill.style.width = `${pct}%`;
  el.ingestMessage.textContent = message || "";
}

async function fetchStatus() {
  if (window.location.protocol === "file:") {
    el.mongoStatusBadge.className = "status-pill mongo-pill disconnected";
    el.mongoStatusText.textContent = "Open via http://localhost:8000";
    showAlert(
      "You opened index.html directly from disk (file://). Start the server with 'uvicorn backend.main:app --reload --port 8000' and open http://localhost:8000.",
      "error"
    );
    return;
  }
  try {
    const res = await fetch("/status");
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${res.statusText}`);
    }
    const data = await res.json();
    const mongo = data.mongodb || {};
    state.lastMongoStatus = mongo;

    // LLM badge
    const providerLabel = data.llm_provider === "groq" ? "Groq" : "Gemini";
    el.llmBadgeText.textContent = `${providerLabel} · ${data.llm_model || ""}`.trim();
    if (!data.llm_configured) {
      el.llmBadgeText.textContent += " (Key Missing)";
    }

    if (mongo.collection && el.collectionFootnote) {
      el.collectionFootnote.textContent = mongo.collection;
    }

    // MongoDB badge
    if (mongo.connected) {
      el.mongoStatusBadge.className = "status-pill mongo-pill connected";
      el.mongoStatusText.textContent = `MongoDB · ${mongo.total_chunks} chunks`;
      el.mongoStatusBadge.title = `DB: ${mongo.db_name} | Collection: ${mongo.collection}`;
    } else {
      el.mongoStatusBadge.className = "status-pill mongo-pill disconnected";
      el.mongoStatusText.textContent = "MongoDB Disconnected";
      el.mongoStatusBadge.title = mongo.error || "Check MONGODB_URI in .env";
    }

    // Active document indicator
    const docs = mongo.documents || [];
    if (docs.length === 0) {
      el.activeDocText.textContent = "No document ingested";
    } else if (docs.length === 1) {
      el.activeDocText.textContent = docs[0].doc_name;
    } else {
      el.activeDocText.textContent = `${docs.length} documents active`;
    }

    // Document filter select (show when >= 1 doc so judges can focus if desired)
    const prevVal = el.docFilterSelect.value;
    if (docs.length > 1) {
      el.docFilterSection.classList.remove("hidden");
      el.docFilterSelect.innerHTML =
        '<option value="">All ingested documents</option>' +
        docs
          .map(
            (d) =>
              `<option value="${escapeHtml(d.doc_name)}">${escapeHtml(d.doc_name)} (${d.chunk_count} chunks)</option>`
          )
          .join("");
      if (docs.some((d) => d.doc_name === prevVal)) {
        el.docFilterSelect.value = prevVal;
      }
    } else {
      el.docFilterSection.classList.add("hidden");
      el.docFilterSelect.innerHTML = '<option value="">All ingested documents</option>';
    }

    // Stats grid
    const maxPages = docs.reduce((sum, d) => sum + (Number(d.max_page) || 0), 0);
    el.statPages.textContent = maxPages;
    el.statChunks.textContent = mongo.total_chunks || 0;
    el.statTables.textContent = mongo.table_chunks || 0;
    el.statText.textContent = mongo.text_chunks || 0;

    if (state.isIngesting && data.ingest_progress) {
      updateProgressUI(data.ingest_progress);
    }
  } catch (err) {
    el.mongoStatusBadge.className = "status-pill mongo-pill disconnected";
    el.mongoStatusText.textContent = "API Offline";
    el.mongoStatusBadge.title = err.message || "FastAPI backend unreachable";
    console.error("Status fetch failed:", err);
  }
}

// ---------------------------------------------------------------------------
// PDF Upload & Ingestion
// ---------------------------------------------------------------------------

function setSelectedFile(file) {
  hideAlert();
  if (!file) {
    state.selectedFile = null;
    el.selectedFileBar.classList.add("hidden");
    el.ingestBtn.disabled = true;
    el.pdfInput.value = "";
    return;
  }
  if (!file.name.toLowerCase().endsWith(".pdf")) {
    showAlert("Please select a valid PDF (.pdf) file.", "error");
    return;
  }
  state.selectedFile = file;
  el.selectedFileName.textContent = file.name;
  el.selectedFileSize.textContent = formatBytes(file.size);
  el.selectedFileBar.classList.remove("hidden");
  el.ingestBtn.disabled = state.isIngesting;
}

async function handleIngest() {
  if (!state.selectedFile || state.isIngesting) return;

  state.isIngesting = true;
  el.ingestBtn.disabled = true;
  el.clearChunksBtn.disabled = true;
  hideAlert();

  el.ingestProgressBox.classList.remove("hidden");
  updateProgressUI({
    stage: "extracting",
    message: `Uploading ${state.selectedFile.name}...`,
    pages_processed: 0,
    total_pages: 0,
  });

  state.progressTimer = setInterval(fetchStatus, 700);

  const formData = new FormData();
  formData.append("file", state.selectedFile);
  formData.append("replace_existing", String(el.replaceExistingChk.checked));

  try {
    const res = await fetch("/upload", {
      method: "POST",
      body: formData,
    });
    const rawText = await res.text();
    let data = {};
    try {
      data = rawText ? JSON.parse(rawText) : {};
    } catch {
      throw new Error(`Server returned unexpected response (HTTP ${res.status}): ${rawText.slice(0, 180)}`);
    }
    if (!res.ok) {
      throw new Error(data.detail || `PDF ingestion failed (HTTP ${res.status}).`);
    }

    updateProgressUI({
      stage: "done",
      message: `Completed in ${data.elapsed_seconds}s (${data.total_pages} pages, ${data.total_chunks} chunks stored).`,
    });

    showAlert(
      `Ingested "${data.doc_name}": ${data.total_pages} pages, ${data.total_chunks} chunks (${data.text_chunks} text, ${data.table_chunks} table) stored in MongoDB.`,
      "success"
    );
    await fetchStatus();
  } catch (err) {
    updateProgressUI({
      stage: "error",
      message: err.message,
    });
    showAlert(err.message, "error");
  } finally {
    if (state.progressTimer) {
      clearInterval(state.progressTimer);
      state.progressTimer = null;
    }
    state.isIngesting = false;
    el.ingestBtn.disabled = !state.selectedFile;
    el.clearChunksBtn.disabled = false;
  }
}

async function handleClearChunks() {
  if (!state.clearConfirmArmed) {
    state.clearConfirmArmed = true;
    el.clearChunksBtn.classList.add("confirming");
    el.clearChunksBtn.textContent = "Click again to confirm clear";
    state.clearConfirmTimer = setTimeout(() => {
      state.clearConfirmArmed = false;
      el.clearChunksBtn.classList.remove("confirming");
      el.clearChunksBtn.textContent = "Clear Existing Chunks";
    }, 3800);
    return;
  }

  clearTimeout(state.clearConfirmTimer);
  state.clearConfirmArmed = false;
  el.clearChunksBtn.classList.remove("confirming");
  el.clearChunksBtn.textContent = "Clearing...";
  el.clearChunksBtn.disabled = true;

  try {
    const res = await fetch("/clear", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Failed to clear chunks.");
    }
    showAlert(data.message, "success");
    el.ingestProgressBox.classList.add("hidden");
    await fetchStatus();
  } catch (err) {
    showAlert(err.message, "error");
  } finally {
    el.clearChunksBtn.disabled = false;
    el.clearChunksBtn.textContent = "Clear Existing Chunks";
  }
}

// ---------------------------------------------------------------------------
// Quick-Test Evaluation Questions
// ---------------------------------------------------------------------------

async function loadEvalQuestions() {
  try {
    const res = await fetch("/static/eval_questions.json");
    const items = await res.json();
    el.evalQuestionsList.innerHTML = items
      .map(
        (item, idx) => `
        <button class="eval-btn" data-question="${escapeHtml(item.question)}" title="Run live RAG query">
          <span class="eval-num">${escapeHtml(item.id ?? idx + 1)}</span>
          <span class="eval-body">
            <span class="eval-tag">${escapeHtml(item.tag || `Test ${idx + 1}`)}</span>
            <span class="eval-text">${escapeHtml(item.question)}</span>
          </span>
        </button>`
      )
      .join("");

    el.evalQuestionsList.querySelectorAll(".eval-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const q = btn.getAttribute("data-question");
        if (q && !state.isAsking) {
          closeMobileSidebar();
          submitQuestion(q);
        }
      });
    });
  } catch (err) {
    el.evalQuestionsList.innerHTML =
      '<div class="eval-loading">Could not load eval_questions.json</div>';
  }
}

// ---------------------------------------------------------------------------
// Chat UI & Live RAG Submission
// ---------------------------------------------------------------------------

function appendUserMessage(text) {
  el.welcomeState.classList.add("hidden");
  const row = document.createElement("div");
  row.className = "msg-row user";
  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.textContent = text;
  row.appendChild(bubble);
  el.chatMessages.appendChild(row);
  scrollChatToBottom();
}

function appendLoadingMessage() {
  const row = document.createElement("div");
  row.className = "msg-row assistant";
  row.innerHTML = `
    <div class="msg-bubble">
      <div class="msg-header">
        <span class="msg-role">KLH Assistant</span>
        <span class="meta-pill">Retrieving from MongoDB &amp; generating...</span>
      </div>
      <div class="typing-dots" aria-label="Loading answer">
        <span></span><span></span><span></span>
      </div>
    </div>`;
  el.chatMessages.appendChild(row);
  scrollChatToBottom();
  return row;
}

function buildSourcesPanel(sources, retrievalMs) {
  if (!sources || sources.length === 0) {
    return `
      <details class="sources-details">
        <summary>
          <span class="summary-left">
            <span class="chevron">&#9654;</span>
            <span>Retrieved Sources (MongoDB) &middot; 0 chunks</span>
          </span>
        </summary>
        <div class="sources-list">
          <div class="source-card">No matching chunks were retrieved from MongoDB.</div>
        </div>
      </details>`;
  }

  const cards = sources
    .map((src, idx) => {
      const isTable = Boolean(src.is_table);
      const badgeClass = isTable ? "table" : "";
      const badgeText = isTable ? "TABLE" : "TEXT";
      const contentHtml = isTable
        ? renderMarkdown(src.content)
        : escapeHtml(src.content);

      const terms = (src.matched_terms || [])
        .map((t) => `<span class="matched-chip">${escapeHtml(t)}</span>`)
        .join("");

      const pageBadge =
        src.printed_page && Number(src.printed_page) !== Number(src.page_number)
          ? `PDF p.${escapeHtml(src.page_number)} (Printed p.${escapeHtml(src.printed_page)})`
          : `Page ${escapeHtml(src.page_number)}`;

      return `
        <div class="source-card">
          <div class="source-top">
            <div class="source-badges">
              <span class="src-badge rank">#${idx + 1}</span>
              <span class="src-badge ${badgeClass}">${badgeText}</span>
              <span class="src-badge page">${pageBadge}</span>
              <span class="src-badge">${escapeHtml(src.doc_name)}</span>
            </div>
            <div class="src-score">
              Score ${Number(src.score).toFixed(3)}
              <span class="src-score-detail">(sem ${Number(src.semantic_score).toFixed(3)} + boost ${Number(src.keyword_boost).toFixed(3)})</span>
            </div>
          </div>
          <div class="src-section">Section: ${escapeHtml(src.section_name)}</div>
          <div class="src-content ${isTable ? "table-content" : ""}">${contentHtml}</div>
          ${terms ? `<div class="matched-terms"><span class="matched-label">Matched:</span>${terms}</div>` : ""}
        </div>`;
    })
    .join("");

  return `
    <details class="sources-details">
      <summary>
        <span class="summary-left">
          <span class="chevron">&#9654;</span>
          <span>Retrieved Sources (MongoDB) &middot; ${sources.length} chunks</span>
        </span>
        <span class="meta-pill">${retrievalMs ?? 0} ms</span>
      </summary>
      <div class="sources-list">${cards}</div>
    </details>`;
}

function renderAssistantResult(row, data) {
  const answer = (data.answer || "").trim();
  const isRefusal =
    answer.replace(/\.$/, "") === NOT_AVAILABLE_EXACT.replace(/\.$/, "");

  const statusPill = isRefusal
    ? '<span class="meta-pill not-found">Not in Document</span>'
    : '<span class="meta-pill grounded">Grounded</span>';

  const bodyHtml = isRefusal
    ? `<div class="refusal-box">${escapeHtml(NOT_AVAILABLE_EXACT)}</div>`
    : `<div class="answer-body">${renderMarkdown(answer)}</div>`;

  const noteHtml = data.note
    ? `<p style="margin:8px 0 0;font-size:12px;color:#64748b;">${escapeHtml(data.note)}</p>`
    : "";

  const timingPill = data.total_ms
    ? `<span class="meta-pill">${Math.round(data.total_ms)} ms</span>`
    : "";

  const modelPill = data.model
    ? `<span class="meta-pill">${escapeHtml(data.model)}</span>`
    : "";

  row.innerHTML = `
    <div class="msg-bubble">
      <div class="msg-header">
        <span class="msg-role">KLH Assistant</span>
        <div class="msg-meta">
          ${statusPill}
          ${modelPill}
          ${timingPill}
        </div>
      </div>
      ${bodyHtml}
      ${noteHtml}
      ${buildSourcesPanel(data.sources, data.retrieval_ms)}
    </div>`;
  scrollChatToBottom();
}

function renderAssistantError(row, errMsg) {
  row.innerHTML = `
    <div class="msg-bubble" style="border-color:#fecaca;background:#fef2f2;">
      <div class="msg-header">
        <span class="msg-role" style="color:#991b1b;">Error</span>
      </div>
      <div style="color:#991b1b;font-size:13.5px;">${escapeHtml(errMsg)}</div>
    </div>`;
  scrollChatToBottom();
}

function setAskingState(busy) {
  state.isAsking = busy;
  el.sendBtn.disabled = busy;
  el.evalQuestionsList.querySelectorAll(".eval-btn").forEach((b) => {
    b.disabled = busy;
  });
}

async function submitQuestion(rawQuestion) {
  const question = (rawQuestion || "").trim();
  if (!question || state.isAsking) return;

  setAskingState(true);
  el.questionInput.value = "";
  autoResizeInput();

  appendUserMessage(question);
  const loadingRow = appendLoadingMessage();

  const selectedDoc = el.docFilterSelect.value || null;

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        doc_name: selectedDoc,
        top_k: 6,
      }),
    });
    const rawText = await res.text();
    let data = {};
    try {
      data = rawText ? JSON.parse(rawText) : {};
    } catch {
      throw new Error(`Server returned unexpected response (HTTP ${res.status}): ${rawText.slice(0, 180)}`);
    }
    if (!res.ok) {
      throw new Error(data.detail || `Failed to generate answer (HTTP ${res.status}).`);
    }
    renderAssistantResult(loadingRow, data);
  } catch (err) {
    renderAssistantError(loadingRow, err.message);
  } finally {
    setAskingState(false);
    el.questionInput.focus();
  }
}

function clearChatHistory() {
  el.chatMessages.querySelectorAll(".msg-row").forEach((n) => n.remove());
  el.welcomeState.classList.remove("hidden");
}

function autoResizeInput() {
  el.questionInput.style.height = "auto";
  el.questionInput.style.height = `${Math.min(el.questionInput.scrollHeight, 140)}px`;
}

function closeMobileSidebar() {
  el.sidebar.classList.remove("open");
  el.sidebarBackdrop.classList.add("hidden");
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------

el.dropzone.addEventListener("click", () => el.pdfInput.click());
el.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    el.pdfInput.click();
  }
});

el.pdfInput.addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) {
    setSelectedFile(e.target.files[0]);
  }
});

["dragenter", "dragover"].forEach((evt) => {
  el.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    e.stopPropagation();
    el.dropzone.classList.add("drag-over");
  });
});

["dragleave", "drop"].forEach((evt) => {
  el.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    e.stopPropagation();
    el.dropzone.classList.remove("drag-over");
  });
});

el.dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) setSelectedFile(file);
});

el.removeFileBtn.addEventListener("click", () => setSelectedFile(null));
el.ingestBtn.addEventListener("click", handleIngest);
el.clearChunksBtn.addEventListener("click", handleClearChunks);
el.mongoStatusBadge.addEventListener("click", fetchStatus);

el.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  submitQuestion(el.questionInput.value);
});

el.questionInput.addEventListener("input", autoResizeInput);
el.questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    submitQuestion(el.questionInput.value);
  }
});

el.clearChatBtn.addEventListener("click", clearChatHistory);

el.sidebarToggleBtn.addEventListener("click", () => {
  el.sidebar.classList.toggle("open");
  el.sidebarBackdrop.classList.toggle("hidden", !el.sidebar.classList.contains("open"));
});
el.sidebarBackdrop.addEventListener("click", closeMobileSidebar);

// Initialize
fetchStatus();
loadEvalQuestions();
