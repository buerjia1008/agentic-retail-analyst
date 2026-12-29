/* Retail Analyst Agent UI — vanilla JS, SSE streaming, no external deps. */
const state = {
  config: null,
  running: false,
  history: [],
  activeAssistant: null,
  welcomeHtml: "",
};
const HISTORY_KEY = "retail-agent-chat-history-v1";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function escapeHtml(s) {
  return String(s == null ? "" : s)
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

function fmtMs(ms) {
  if (ms == null) return "";
  if (ms < 1000) return Math.round(ms) + " ms";
  return (ms / 1000).toFixed(2) + " s";
}

function fmtNum(n) {
  if (n == null) return "";
  return Number(n).toLocaleString("en-US");
}

function renderMarkdown(text) {
  if (!text) return "";
  let t = escapeHtml(text).replace(/\r\n/g, "\n");
  // fenced code blocks
  const blocks = [];
  t = t.replace(/```[a-zA-Z0-9_-]*\n([\s\S]*?)```/g, (m, code) => {
    blocks.push(code);
    return `\u0000CODE${blocks.length - 1}\u0000`;
  });
  t = t.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  t = t.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  const lines = t.split("\n");
  const out = [];
  let listType = null;
  let para = [];
  function flushPara() {
    if (para.length) { out.push("<p>" + para.join("<br/>") + "</p>"); para = []; }
  }
  function closeList() { if (listType) { out.push(`</${listType}>`); listType = null; } }
  for (const line of lines) {
    const trimmed = line.trim();
    const codeMatch = trimmed.match(/^\u0000CODE(\d+)\u0000$/);
    if (codeMatch) {
      flushPara(); closeList();
      const code = blocks[Number(codeMatch[1])];
      out.push(`<pre><code>${code}</code></pre>`);
      continue;
    }
    if (!trimmed) { flushPara(); closeList(); continue; }
    const h = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (h) { flushPara(); closeList(); out.push(`<h3>${h[2]}</h3>`); continue; }
    const ul = trimmed.match(/^[-*•]\s+(.*)$/);
    if (ul) {
      flushPara();
      if (listType !== "ul") { closeList(); out.push("<ul>"); listType = "ul"; }
      out.push(`<li>${ul[1]}</li>`);
      continue;
    }
    const ol = trimmed.match(/^\d+[.)]\s+(.*)$/);
    if (ol) {
      flushPara();
      if (listType !== "ol") { closeList(); out.push("<ol>"); listType = "ol"; }
      out.push(`<li>${ol[1]}</li>`);
      continue;
    }
    closeList();
    para.push(line);
  }
  flushPara(); closeList();
  return out.join("\n");
}

function renderObservation(obs, toolName) {
  if (!obs || obs.type === "empty") return `<div class="table-note">（无返回内容）</div>`;
  if (obs.type === "sql_result") {
    const rows = obs.rows || [];
    let html = "";
    if (obs.sql) {
      html += `<div class="code-wrap"><button class="copy-btn">复制 SQL</button><pre class="sql-code">${escapeHtml(obs.sql)}</pre></div>`;
    }
    html += `<div class="chip-row">
      <span class="chip info">返回 ${obs.row_count ?? rows.length} 行</span>
      ${obs.duration_ms != null ? `<span class="chip">SQL 耗时 ${obs.duration_ms} ms</span>` : ""}
      ${obs.truncated ? `<span class="chip warn">结果已截断</span>` : ""}
    </div>`;
    if (rows.length) {
      const cols = obs.columns && obs.columns.length ? obs.columns : Object.keys(rows[0]);
      const shown = rows.slice(0, 8);
      html += `<div class="table-wrap"><table class="result-table"><thead><tr>${cols.map(c => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead><tbody>`;
      for (const row of shown) {
        html += "<tr>" + cols.map(c => `<td>${escapeHtml(row[c])}</td>`).join("") + "</tr>";
      }
      html += "</tbody></table></div>";
      if (rows.length > shown.length) html += `<div class="table-note">共 ${rows.length} 行，仅预览前 ${shown.length} 行</div>`;
    }
    return html;
  }
  if (obs.type === "sql_error") {
    return `<div class="obs-error">SQL 执行失败：${escapeHtml(obs.error)}</div>
      ${obs.sql ? `<div class="code-wrap"><button class="copy-btn">复制 SQL</button><pre class="sql-code">${escapeHtml(obs.sql)}</pre></div>` : ""}`;
  }
  if (obs.type === "schema") {
    const cols = obs.columns || [];
    const profile = obs.profile || {};
    let html = `<div class="chip-row">
      <span class="chip">${cols.length} 列字段（含业务语义）</span>
      ${profile.table_row_count ? `<span class="chip">${fmtNum(profile.table_row_count)} 行</span>` : ""}
      ${profile.date_range ? `<span class="chip">${escapeHtml(profile.date_range[0] || "")} ~ ${escapeHtml(profile.date_range[1] || "")}</span>` : ""}
    </div><div class="schema-grid" style="margin-top:6px">`;
    for (const c of cols) {
      html += `<div class="schema-col"><div><span class="sc-name">${escapeHtml(c.name)}</span><span class="sc-type">${escapeHtml(c.type)}</span></div><div class="sc-desc">${escapeHtml(c.description || "")}</div></div>`;
    }
    html += "</div>";
    return html;
  }
  if (obs.type === "profile") {
    const p = obs.profile || {};
    return `<div class="chip-row">${Object.entries(p).filter(([, v]) => typeof v !== "object").map(([k, v]) => `<span class="chip">${escapeHtml(k)}: ${escapeHtml(v)}</span>`).join("")}</div>`;
  }
  if (obs.type === "definitions") {
    const results = obs.results || [];
    if (!results.length) return `<div class="table-note">未检索到口径笔记（不注入任何内容）</div>`;
    return results.map(r => `<div class="note-card"><b>[${escapeHtml(r.id)}] ${escapeHtml(r.title)}</b><div>${escapeHtml(r.text)}</div><div class="table-note">score ${escapeHtml(r.score)}</div></div>`).join("");
  }
  if (obs.type === "route") {
    const matched = (obs.matched || []).length ? obs.matched.join(", ") : "无（回退通用分析专家）";
    return `<div class="route-card">
      <div class="route-head"><span class="route-badge">Supervisor</span><b>${escapeHtml(obs.specialist || obs.domain || "")}</b></div>
      <div class="table-note">匹配关键词：${escapeHtml(matched)}</div>
      <div class="table-note">路由依据：${escapeHtml(obs.reason || "")}</div>
    </div>`;
  }
  if (obs.type === "escalation") {
    return `<div class="obs-warn"><b>Verifier 未通过，触发升级兜底（Senior Analyst）</b><ul>${(obs.issues || []).map(x => `<li>${escapeHtml(x)}</li>`).join("")}</ul></div>`;
  }
  if (obs.type === "text") return `<pre class="args-block">${escapeHtml(obs.text)}</pre>`;
  return `<pre class="args-block">${escapeHtml(JSON.stringify(obs.data || obs, null, 2))}</pre>`;
}

function toolBadgeClass(kind) {
  return kind === "sql" ? "kind-sql" : kind === "schema" ? "kind-schema" : kind === "knowledge" ? "kind-knowledge" : kind === "answer" ? "kind-answer" : kind === "route" ? "kind-route" : kind === "escalation" ? "kind-escalation" : "";
}

function renderStepCard(step, opts = {}) {
  const kind = step.tool_kind || "default";
  const toolName = step.tool_name || "step";
  const num = step.step_number || "";
  const duration = step.duration_ms != null ? fmtMs(step.duration_ms) : "";
  const tokens = step.tokens || {};
  const tokenText = (tokens.input != null || tokens.output != null) ? `${fmtNum(tokens.input || 0)} / ${fmtNum(tokens.output || 0)} tok` : "";
  const defaultCollapsed = kind === "schema" && !opts.expandAll;
  const card = document.createElement("div");
  card.className = `step-card kind-${kind}${defaultCollapsed ? " collapsed" : ""}`;
  card.dataset.step = String(num);
  let bodyHtml = "";
  if (step.reasoning) {
    bodyHtml += `<div class="section-label">思考过程 · REASONING</div><div class="reason-text">${escapeHtml(step.reasoning)}</div>`;
  }
  if (step.tool_calls && step.tool_calls.length) {
    bodyHtml += `<div class="section-label">工具调用 · TOOL CALL</div>`;
    for (const call of step.tool_calls) {
      const args = call.arguments;
      const argsStr = typeof args === "string" ? args : JSON.stringify(args, null, 2);
      bodyHtml += `<div class="args-block"><pre>${escapeHtml(call.name)}(${escapeHtml(argsStr)})</pre></div>`;
    }
  }
  if (kind !== "answer") {
    bodyHtml += `<div class="section-label">工具返回 · OBSERVATION</div>${renderObservation(step.observation, toolName)}`;
  } else {
    bodyHtml += `<div class="table-note">最终回答见下方正文。</div>`;
  }
  if (step.error) bodyHtml += `<div class="obs-error" style="margin-top:6px">${escapeHtml(step.error)}</div>`;
  card.innerHTML = `
    <div class="step-head">
      <span class="step-idx">${escapeHtml(num)}</span>
      <span class="tool-badge ${toolBadgeClass(kind)}">${escapeHtml(toolName)}</span>
      <span class="step-title">${escapeHtml(step.tool_label || toolName)}</span>
      <span class="step-meta">${[duration, tokenText].filter(Boolean).join(" · ")}</span>
      <span class="chev">▾</span>
    </div>
    <div class="step-body">${bodyHtml}</div>`;
  card.querySelector(".step-head").addEventListener("click", () => card.classList.toggle("collapsed"));
  return card;
}

function pathNodeInfo(step) {
  const kind = step.tool_kind || "default";
  const icon = kind === "sql" ? "SQL" : kind === "schema" ? "▦" : kind === "knowledge" ? "⌕" : kind === "answer" ? "✓" : kind === "route" ? "⇄" : kind === "escalation" ? "↑" : "•";
  let sub = "";
  if (step.duration_ms != null) sub = fmtMs(step.duration_ms);
  const obs = step.observation || {};
  if (obs.type === "sql_result") sub = `${obs.row_count ?? ""} 行 · ${sub}`;
  else if (obs.type === "sql_error") sub = "SQL 错误";
  else if (obs.type === "schema") sub = `${(obs.columns || []).length} 列`;
  else if (obs.type === "definitions") sub = `命中 ${(obs.results || []).length} 条`;
  else if (obs.type === "route") sub = obs.domain || "路由";
  else if (obs.type === "escalation") sub = `${(obs.issues || []).length} 项问题 · 升级`;
  return { icon, label: step.tool_label || step.tool_name || "步骤", sub };
}

function renderPath(container, question, steps, running) {
  if (!container) return;
  const nodes = [{ icon: "👤", label: "用户问题", sub: "", kind: "user", step: null }];
  const seenFinal = { done: false };
  for (const step of steps) {
    if (step.tool_name === "final_answer") {
      if (seenFinal.done) continue;
      seenFinal.done = true;
    }
    const info = pathNodeInfo(step);
    nodes.push({ ...info, kind: step.tool_kind || "default", step: step.step_number });
  }
  if (!nodes.some(n => n.kind === "answer")) {
    const thinking = running && steps.length === 0;
    nodes.push({ icon: thinking ? "…" : "✓", label: thinking ? "模型推理中" : "最终回答", sub: running ? "进行中…" : "", kind: thinking ? "thinking" : "answer", step: null });
  }
  let html = "";
  nodes.forEach((n, idx) => {
    const isLast = idx === nodes.length - 1;
    const active = running && isLast;
    const done = !active;
    const cls = ["path-node", n.kind === "user" ? "user" : "", active ? "active" : "", done ? "done" : ""].join(" ").trim();
    html += `<span class="${cls}" data-step="${n.step ?? ""}">
      <span class="node-dot">${active ? "…" : n.kind === "answer" ? "✓" : escapeHtml(n.icon)}</span>
      <span>${escapeHtml(n.label)}</span>${n.sub ? `<span class="node-sub">${escapeHtml(n.sub)}</span>` : ""}
    </span>`;
    if (idx < nodes.length - 1) {
      html += `<span class="path-connector ${done ? "done" : ""} ${running && idx === nodes.length - 2 ? "active" : ""}"></span>`;
    }
  });
  container.innerHTML = html;
  container.querySelectorAll(".path-node").forEach(node => {
    node.addEventListener("click", () => {
      const stepNo = node.dataset.step;
      if (!stepNo) return;
      const card = container.closest(".assistant-card")?.querySelector(`.step-card[data-step="${stepNo}"]`);
      if (card) {
        card.classList.remove("collapsed");
        card.scrollIntoView({ behavior: "smooth", block: "center" });
        card.style.boxShadow = "0 0 0 2px #93c5fd";
        setTimeout(() => (card.style.boxShadow = ""), 1400);
      }
    });
  });
}

function renderMeta(meta) {
  const chips = [];
  if (meta.benchmark) {
    const b = meta.benchmark;
    const ok = b.passed === true;
    const bad = b.passed === false;
    chips.push(`<span class="chip ${ok ? "ok" : bad ? "bad" : ""}">${ok ? "✅" : bad ? "❌" : "•"} 评测题 ${escapeHtml(b.id)}（${escapeHtml(b.split || "")}）· ${ok ? "结果匹配" : bad ? "结果不一致" : "未判定"}</span>`);
  } else {
    chips.push(`<span class="chip">自由提问（不在评测集内）</span>`);
  }
  if (meta.latency_ms != null) chips.push(`<span class="chip">延迟 ${fmtMs(meta.latency_ms)}</span>`);
  if (meta.tokens) chips.push(`<span class="chip">tokens ${fmtNum(meta.tokens.input)} 入 / ${fmtNum(meta.tokens.output)} 出</span>`);
  if (meta.sql_queries != null) chips.push(`<span class="chip">SQL ${meta.sql_queries} 次${meta.failed_sql_queries ? `（失败 ${meta.failed_sql_queries}）` : ""}</span>`);
  if (meta.model_id) chips.push(`<span class="chip">${escapeHtml(meta.model_id)}</span>`);
  if (meta.agent_mode) chips.push(`<span class="chip">agent: ${escapeHtml(meta.agent_mode)}</span>`);
  if (meta.route) chips.push(`<span class="chip info">路由 ${escapeHtml(meta.route.domain || "")}</span>`);
  if (meta.verification) {
    const ok = meta.verification.ok;
    chips.push(`<span class="chip ${ok ? "ok" : "bad"}">Verifier ${ok ? "通过" : "未通过"}</span>`);
  }
  if (meta.escalated) chips.push(`<span class="chip warn">升级兜底 · 是</span>`);
  if (meta.knowledge_mode) chips.push(`<span class="chip">口径 ${escapeHtml(meta.knowledge_mode)}</span>`);
  chips.push(`<button class="export-btn">导出 Trace JSON</button>`);
  return chips.join("");
}

function createAssistantCard(question) {
  const wrap = document.createElement("div");
  wrap.className = "msg assistant";
  wrap.innerHTML = `
    <div class="assistant-card">
      <div class="assistant-head">
        <div class="assistant-avatar">RA</div>
        <div>
          <div class="assistant-name">Retail Analyst Agent</div>
          <div class="assistant-mode">只读 SQL · 工具调用 · 结果可核验</div>
        </div>
        <div class="assistant-status"><span class="typing"><i></i><i></i><i></i></span><span class="status-text">正在思考…</span></div>
      </div>
      <div class="path-wrap" style="display:none">
        <div class="path-title"><span class="live-dot"></span> 执行路径 · EXECUTION PATH</div>
        <div class="path-flow"></div>
      </div>
      <div class="steps-mount"></div>
      <div class="answer-block" style="display:none">
        <div class="answer-text"></div>
        <div class="meta-chips"></div>
      </div>
    </div>`;
  return wrap;
}

function appendUserMessage(text) {
  const el = document.createElement("div");
  el.className = "msg user";
  el.innerHTML = `<div class="user-bubble">${escapeHtml(text)}</div>`;
  $("#chat").appendChild(el);
}

function scrollChat() {
  const chat = $("#chat");
  chat.scrollTop = chat.scrollHeight;
}

function hideWelcome() {
  const w = $("#welcome");
  if (w) w.style.display = "none";
}

function setRunning(running) {
  state.running = running;
  const btn = $("#sendBtn");
  btn.disabled = running;
  btn.textContent = running ? "执行中…" : "发送";
}

function parseSSEChunk(buffer, onEvent) {
  let idx;
  while ((idx = buffer.indexOf("\n\n")) >= 0) {
    const raw = buffer.slice(0, idx);
    buffer = buffer.slice(idx + 2);
    let event = "message";
    let dataLines = [];
    for (const line of raw.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
    }
    if (dataLines.length) {
      let payload = null;
      try { payload = JSON.parse(dataLines.join("\n")); } catch (e) { payload = { raw: dataLines.join("\n") }; }
      onEvent(event, payload);
    }
  }
  return buffer;
}

async function sendQuestion(question) {
  question = (question || "").trim();
  if (!question || state.running) return;
  hideWelcome();
  appendUserMessage(question);
  const card = createAssistantCard(question);
  $("#chat").appendChild(card);
  scrollChat();
  setRunning(true);

  const pathWrap = $(".path-wrap", card);
  const pathFlow = $(".path-flow", card);
  const stepsMount = $(".steps-mount", card);
  const answerBlock = $(".answer-block", card);
  const answerText = $(".answer-text", card);
  const metaChips = $(".meta-chips", card);
  const statusEl = $(".assistant-status", card);

  const assistant = { question, steps: [], meta: null };
  state.activeAssistant = assistant;
  renderPath(pathFlow, question, [], true);
  pathWrap.style.display = "";

  let buffer = "";
  try {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (resp.status === 503) {
      const retry = resp.headers.get("Retry-After");
      throw new Error(`服务繁忙，当前并发已满${retry ? `（${retry}s 后可重试）` : ""}`);
    }
    if (!resp.ok || !resp.body) {
      throw new Error(`HTTP ${resp.status}: ${(await resp.text()).slice(0, 300)}`);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let donePayload = null;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      buffer = parseSSEChunk(buffer, (event, payload) => {
        if (event === "step") {
          assistant.steps.push(payload);
          stepsMount.appendChild(renderStepCard(payload));
          renderPath(pathFlow, question, assistant.steps, true);
          $(".status-text", statusEl).textContent = `已执行 ${assistant.steps.length} 步 · 执行中…`;
          scrollChat();
        } else if (event === "done") {
          donePayload = payload;
        } else if (event === "error") {
          const err = document.createElement("div");
          err.className = "obs-error";
          err.textContent = payload.message || "未知错误";
          stepsMount.appendChild(err);
        }
      });
    }
    if (!donePayload) throw new Error("连接中断，未收到 done 事件");
    assistant.meta = {
      answer: donePayload.answer,
      error: donePayload.error,
      latency_ms: donePayload.latency_ms,
      tokens: donePayload.tokens,
      query_audit: donePayload.query_audit || [],
      sql_queries: donePayload.sql_queries,
      failed_sql_queries: donePayload.failed_sql_queries,
      benchmark: donePayload.benchmark,
      model_id: donePayload.model_id,
      knowledge_mode: donePayload.knowledge_mode,
      agent_mode: donePayload.agent_mode,
      route: donePayload.route,
      verification: donePayload.verification,
      escalated: donePayload.escalated,
    };
    statusEl.innerHTML = `<span class="chip ok">完成</span>`;
    renderPath(pathFlow, question, assistant.steps, false);
    answerBlock.style.display = "";
    if (donePayload.error) {
      answerText.innerHTML = `<div class="obs-error">Agent 执行出错：${escapeHtml(donePayload.error)}</div>`;
    } else {
      answerText.innerHTML = renderMarkdown(donePayload.answer || "（无回答）");
    }
    metaChips.innerHTML = renderMeta(assistant.meta);
    const exportBtn = $(".export-btn", metaChips);
    if (exportBtn) {
      exportBtn.addEventListener("click", () => exportTrace(assistant));
    }
    saveHistory(assistant);
  } catch (err) {
    const box = document.createElement("div");
    box.className = "obs-error";
    box.textContent = "请求失败：" + (err && err.message ? err.message : err);
    stepsMount.appendChild(box);
    statusEl.innerHTML = `<span class="chip bad">失败</span>`;
    renderPath(pathFlow, question, assistant.steps, false);
  } finally {
    setRunning(false);
    scrollChat();
  }
}

function exportTrace(assistant) {
  const meta = assistant.meta || {};
  const data = {
    question: assistant.question,
    model: meta.model_id || null,
    agent_mode: meta.agent_mode || null,
    knowledge_mode: meta.knowledge_mode || null,
    steps: assistant.steps,
    final: meta,
    exported_at: new Date().toISOString(),
  };
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `retail-agent-trace-${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

/* --------------------------- history (localStorage) --------------------------- */
function loadHistory() {
  try {
    state.history = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  } catch (e) { state.history = []; }
}

function saveHistory(assistant) {
  state.history.unshift({
    id: "h" + Date.now(),
    ts: Date.now(),
    question: assistant.question,
    steps: assistant.steps,
    meta: assistant.meta,
  });
  state.history = state.history.slice(0, 12);
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(state.history)); } catch (e) {}
  renderHistoryList();
}

function renderHistoryList() {
  const mount = $("#historyList");
  if (!mount) return;
  if (!state.history.length) {
    mount.innerHTML = `<div class="footer-note">还没有会话记录</div>`;
    return;
  }
  mount.innerHTML = state.history.map(item => `
    <button class="history-item" data-id="${item.id}">
      <span class="h-title">${escapeHtml(item.question)}</span>
      <span class="h-time">${new Date(item.ts).toLocaleString("zh-CN", { hour12: false })}</span>
    </button>`).join("");
  mount.querySelectorAll(".history-item").forEach(btn => {
    btn.addEventListener("click", () => {
      const item = state.history.find(h => h.id === btn.dataset.id);
      if (item) renderHistoryItem(item);
      if (window.innerWidth <= 960) $("#sidebar").classList.remove("open");
    });
  });
}

function renderHistoryItem(item) {
  hideWelcome();
  // clear current chat, then render stored Q/A
  const chat = $("#chat");
  chat.innerHTML = "";
  appendUserMessage(item.question);
  const card = createAssistantCard(item.question);
  chat.appendChild(card);
  const pathWrap = $(".path-wrap", card);
  const pathFlow = $(".path-flow", card);
  const stepsMount = $(".steps-mount", card);
  pathWrap.style.display = "";
  for (const step of item.steps || []) stepsMount.appendChild(renderStepCard(step, { expandAll: true }));
  renderPath(pathFlow, item.question, item.steps || [], false);
  $(".assistant-status", card).innerHTML = `<span class="chip ok">历史记录</span>`;
  const answerBlock = $(".answer-block", card);
  answerBlock.style.display = "";
  $(".answer-text", card).innerHTML = item.meta && item.meta.error
    ? `<div class="obs-error">${escapeHtml(item.meta.error)}</div>`
    : renderMarkdown(item.meta && item.meta.answer || "（无回答）");
  const metaChips = $(".meta-chips", card);
  metaChips.innerHTML = renderMeta(item.meta || {});
  const exportBtn = $(".export-btn", metaChips);
  if (exportBtn) exportBtn.addEventListener("click", () => exportTrace(item));
  scrollChat();
}

/* --------------------------- config / sidebar --------------------------- */
function renderSuggestions() {
  const mount = $("#suggestions");
  const examples = (state.config?.examples || []).slice(0, 6);
  mount.innerHTML = examples.map(ex => `
    <button class="suggestion-card" data-question="${escapeHtml(ex.question)}">
      <span class="sg-tag">${escapeHtml(ex.tag || ex.id)}</span>
      <span class="sg-q">${escapeHtml(ex.question)}</span>
    </button>`).join("");
  mount.querySelectorAll(".suggestion-card").forEach(b => b.addEventListener("click", () => sendQuestion(b.dataset.question)));
}

function renderSidebar() {
  const cfg = state.config || {};
  // examples
  const exMount = $("#examples");
  exMount.innerHTML = (cfg.examples || []).map(ex => `
    <button class="example-item" data-question="${escapeHtml(ex.question)}">
      <span class="ex-tag">${escapeHtml(ex.id)}</span>${escapeHtml(ex.tag || "")}
    </button>`).join("");
  exMount.querySelectorAll(".example-item").forEach(b => b.addEventListener("click", () => {
    sendQuestion(b.dataset.question);
    if (window.innerWidth <= 960) $("#sidebar").classList.remove("open");
  }));
  // dataset stats
  const ds = cfg.dataset || {};
  $("#datasetStats").innerHTML = `
    <div class="stat-cell"><div class="v">${fmtNum(ds.rows_)}</div><div class="k">交易行</div></div>
    <div class="stat-cell"><div class="v">${escapeHtml(ds.countries ?? "-")}</div><div class="k">国家</div></div>
    <div class="stat-cell"><div class="v">${fmtNum(ds.products)}</div><div class="k">商品码</div></div>
    <div class="stat-cell"><div class="v">${fmtNum(ds.customers)}</div><div class="k">客户</div></div>
    <div class="stat-cell" style="grid-column:1/-1"><div class="v">${escapeHtml(ds.period || "")}</div><div class="k">时间范围</div></div>`;
  // benchmark
  const b = cfg.benchmark || {};
  const parts = [];
  for (const [key, label] of [["dev", "dev"], ["test", "test"], ["hard", "hard"]]) {
    if (b[key]) parts.push(`${label} <b>${b[key].passed}/${b[key].total}</b>`);
  }
  const c = cfg.agent_mode ? `多智能体 · 5 类专家子智能体 · Verifier 兜底` : "";
  $("#benchSummary").innerHTML = `评测结果：${parts.join(" · ") || "—"}${c ? `<br/>${c}` : ""}`;
  // top status pill
  const modelPill = $("#modelPill");
  if (modelPill && cfg.model_id) modelPill.textContent = cfg.model_id;
  // capability strip
  const capMount = $("#capStrip");
  if (capMount) {
    capMount.innerHTML = (cfg.capabilities || []).map(cap => `
      <span class="cap-item" title="${escapeHtml(cap.desc || "")}">
        <span class="cap-icon">${escapeHtml(cap.icon || "•")}</span>
        <span class="cap-title">${escapeHtml(cap.title || "")}</span>
      </span>`).join("");
  }
}

async function init() {
  loadHistory();
  state.welcomeHtml = $("#chat").innerHTML;
  try {
    const resp = await fetch("/api/config");
    state.config = await resp.json();
  } catch (e) {
    state.config = { examples: [], dataset: {}, benchmark: {}, capabilities: [] };
  }
  renderSuggestions();
  renderSidebar();
  renderHistoryList();

  // input handling
  const input = $("#questionInput");
  const autoGrow = () => { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 130) + "px"; };
  input.addEventListener("input", autoGrow);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      const q = input.value;
      if (q.trim() && !state.running) { input.value = ""; autoGrow(); sendQuestion(q); }
    }
  });
  $("#sendBtn").addEventListener("click", () => {
    const q = input.value;
    if (q.trim() && !state.running) { input.value = ""; autoGrow(); sendQuestion(q); }
  });
  $("#newChatBtn").addEventListener("click", () => {
    if (state.running) return;
    const chat = $("#chat");
    chat.innerHTML = state.welcomeHtml;
    renderSuggestions();
    scrollChat();
    if (window.innerWidth <= 960) $("#sidebar").classList.remove("open");
  });
  $("#menuBtn").addEventListener("click", () => $("#sidebar").classList.toggle("open"));
  // click delegation for suggestion cards rendered from welcome template
  $("#chat").addEventListener("click", (e) => {
    const card = e.target.closest(".suggestion-card");
    if (card) sendQuestion(card.dataset.question);
  });
  // deep link: /?q=<question>
  const params = new URLSearchParams(window.location.search);
  const autoQ = params.get("q");
  if (autoQ) setTimeout(() => sendQuestion(autoQ), 250);
}

document.addEventListener("DOMContentLoaded", init);
