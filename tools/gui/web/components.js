// tools/gui/web/components.js — Pure HTML component builders for chat stream, gates, tools, and sparklines.

import { escapeHtml, renderMarkdown, renderUnifiedDiff, renderUserText } from "./markdown.js";
import { fmtTok } from "./store.js";
import { t } from "./i18n.js";

export function renderSparkline(values, color = "var(--accent)", maxHint = 0) {
  const vals = values?.length ? values : [0];
  const w = 240;
  const h = 34;
  const max = Math.max(maxHint, ...vals, 1);
  const step = vals.length > 1 ? w / (vals.length - 1) : w;
  const pts = vals.map((v, i) => `${(i * step).toFixed(1)},${(h - 2 - (Math.max(0, v) / max) * (h - 5)).toFixed(1)}`);
  const area = `0,${h} ${pts.join(" ")} ${w},${h}`;
  return (
    `<svg class="sparkline" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">` +
    `<polygon points="${area}" fill="${color}" fill-opacity="0.14"></polygon>` +
    `<polyline points="${pts.join(" ")}" fill="none" stroke="${color}" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"></polyline>` +
    `</svg>`
  );
}

const _PREVIEWABLE_RE = /\.(html?|svg|png|jpe?g|webp|gif|bmp|ico|md|markdown|pdf|json|css|m?js|tsx?|jsx|py|sh|ya?ml|toml|xml|sql|csv|txt|log)$/i;

export function todoStats(items) {
  const list = Array.isArray(items) ? items : [];
  const total = list.length;
  const done = list.filter((x) => x?.status === "completed").length;
  const active = list.find((x) => x?.status === "in_progress") || null;
  const nextPending = list.find((x) => x?.status !== "completed") || null;
  const pct = total ? Math.round((done / total) * 100) : 0;
  const allDone = total > 0 && done === total;
  return { list, total, done, active, nextPending, pct, allDone };
}

export function renderTodoListItems(items) {
  const list = Array.isArray(items) ? items : [];
  return (
    `<div class="todo-list">` +
    list.map((it) => {
      const st = it?.status === "completed" ? "completed" : it?.status === "in_progress" ? "in_progress" : "pending";
      const ico = st === "completed"
        ? `<span class="todo-ico done" aria-hidden="true">✓</span>`
        : st === "in_progress"
          ? `<span class="todo-ico active" aria-hidden="true"><span class="todo-pulse"></span></span>`
          : `<span class="todo-ico pending" aria-hidden="true">○</span>`;
      return `<div class="todo-item st-${st}">${ico}<span class="todo-item-text">${escapeHtml(it?.content || "")}</span></div>`;
    }).join("") +
    `</div>`
  );
}

export function fmtDuration(sec) {
  const s = Number(sec);
  if (!Number.isFinite(s) || s < 0) return "";
  if (s < 1) return `${Math.round(s * 1000)}ms`;
  if (s < 60) return `${s.toFixed(1)}s`;
  const m = Math.floor(s / 60);
  const rem = Math.round(s % 60);
  return rem === 60 ? `${m + 1}m 0s` : `${m}m ${rem}s`;
}

export function renderToolCard({ id, name, args, label, detail, is_gui, output, is_error, done = true, open = false, elapsed = null }) {
  const elapsedHtml = (done && elapsed != null && Number.isFinite(Number(elapsed)))
    ? `<span class="tool-elapsed">${escapeHtml(fmtDuration(elapsed))}</span>`
    : "";
  let argsObj = args;
  if (typeof args === "string") {
    try { argsObj = JSON.parse(args); } catch { argsObj = null; }
  }
  if (name === "todo_write" && Array.isArray(argsObj?.items) && argsObj.items.length > 0) {
    const st = todoStats(argsObj.items);
    const summary = st.active ? st.active.content : st.allDone ? t("todo_all_done") : (st.nextPending?.content || "");
    const cls = ["tool-card", "todo-card", is_error ? "error" : "", open ? "open" : ""].filter(Boolean).join(" ");
    const pillCls = st.allDone ? "done" : st.active ? "active" : "";
    const statusHtml = !done
      ? `<span class="tool-status"><span class="spinner" style="display:inline-block;width:11px;height:11px;vertical-align:-2px"></span> ${escapeHtml(t("tool_running"))}</span>`
      : is_error
        ? `<span class="tool-status err">${escapeHtml(t("tool_error"))}</span>`
        : `<span class="todo-chev" aria-hidden="true">▸</span>`;
    return (
      `<div class="${cls}" data-tool-id="${escapeHtml(id || "")}">` +
      `<button class="tool-head" type="button" data-action="toggle-tool">` +
      `<span class="tool-badge">${escapeHtml(t("todo_badge"))}</span>` +
      `<span class="todo-pill ${pillCls}">${st.done}/${st.total}</span>` +
      `<span class="tool-detail todo-card-summary">${escapeHtml(summary)}</span>` +
      `<span class="todo-mini-bar" aria-hidden="true"><span class="todo-mini-fill ${st.allDone ? "done" : ""}" style="width:${st.pct}%"></span></span>` +
      `${elapsedHtml}${statusHtml}` +
      `</button>` +
      `<div class="tool-body todo-card-body">${renderTodoListItems(argsObj.items)}</div>` +
      `</div>`
    );
  }
  const cls = ["tool-card", is_gui ? "gui" : "", is_error ? "error" : "", open ? "open" : ""].filter(Boolean).join(" ");
  const badgeText = is_gui ? "🖥 computer use" : (label || name);
  const statusHtml = !done
    ? `<span class="tool-status"><span class="spinner" style="display:inline-block;width:11px;height:11px;vertical-align:-2px"></span> ${escapeHtml(t("tool_running"))}</span>`
    : is_error
      ? `<span class="tool-status err">${escapeHtml(t("tool_error"))}</span>`
      : `<span class="tool-status ok">${escapeHtml(t("tool_done"))}</span>`;
  const rawPath = (argsObj && typeof argsObj.path === "string") ? argsObj.path.trim() : "";
  const canPreview = done && !is_error && rawPath &&
    ["write_file", "edit_file", "view_image", "read_file"].includes(name) &&
    _PREVIEWABLE_RE.test(rawPath);
  const previewBtn = canPreview
    ? `<span class="tool-preview-btn" role="button" tabindex="0" data-preview-path="${escapeHtml(rawPath)}" title="${escapeHtml(t("tool_preview"))}">👁 ${escapeHtml(t("tool_preview"))}</span>`
    : "";
  const argsStr = typeof args === "string" ? args : JSON.stringify(args ?? {}, null, 2);
  const outBlock = output != null
    ? `<div class="tool-section-label">${escapeHtml(t("tool_output"))}</div><div>${escapeHtml(output)}</div>`
    : "";
  return (
    `<div class="${cls}" data-tool-id="${escapeHtml(id || "")}">` +
    `<button class="tool-head" type="button" data-action="toggle-tool">` +
    `<span class="tool-badge">${escapeHtml(badgeText)}</span>` +
    `<span class="tool-detail">${escapeHtml(detail || name)}</span>` +
    `${previewBtn}${elapsedHtml}${statusHtml}` +
    `</button>` +
    `<div class="tool-body">` +
    `<div class="tool-section-label">${escapeHtml(t("tool_args", { name }))}</div>` +
    `<div>${escapeHtml(argsStr)}</div>` +
    `${outBlock}` +
    `</div></div>`
  );
}

export function renderThinkingBox(text, { open = false, streaming = false } = {}) {
  if (!text) return "";
  const lines = text.split("\n").length;
  const label = streaming
    ? t("thinking_stream", { tok: fmtTok(text.length / 4) })
    : lines === 1
      ? t("thought_process", { n: lines })
      : t("thought_lines", { n: lines });
  return (
    `<div class="think-box ${open ? "open" : ""}">` +
    `<button class="think-toggle" type="button" data-action="toggle-think">` +
    `<span class="chev">▸</span><span>${escapeHtml(label)}</span>` +
    `</button>` +
    `<div class="think-content">${escapeHtml(text.trim())}</div>` +
    `</div>`
  );
}

function _parseAskUserArgs(args) {
  const q = String(args?.question || "").trim();
  let rawOpts = args?.options;
  if (typeof rawOpts === "string") {
    try { rawOpts = JSON.parse(rawOpts); } catch { rawOpts = [rawOpts]; }
  }
  const opts = [];
  const values = [];
  for (const o of Array.isArray(rawOpts) ? rawOpts : []) {
    if (o && typeof o === "object") {
      const base = String(o.label || o.title || o.text || o.name || o.value || "").trim();
      const desc = String(o.description || "").trim();
      const val = String(o.value || "").trim();
      const label = desc && desc !== base ? (base ? `${base} — ${desc}` : desc) : base;
      if (!label) continue;
      opts.push(label);
      values.push(val && val !== label ? `${label} (${val})` : label);
    } else {
      const s = String(o || "").trim();
      if (!s) continue;
      opts.push(s);
      values.push(s);
    }
    if (opts.length >= 9) break;
  }
  return { question: q, options: opts, values };
}

function _isUnansweredAskResult(res) {
  if (res === null || res === undefined) return true;
  const s = String(res).trim().toLowerCase();
  return !s || s === "the user gave no answer" || s === "skipped: stopped" || s === "no answer";
}

function renderSavedAskCard(parsed) {
  const opts = parsed.options.map((opt, i) => {
    const val = parsed.values[i] || opt;
    return `<button type="button" class="ask-opt-btn" data-saved-ask-val="${escapeHtml(val)}">` +
      `<span class="mono" style="color:var(--accent);margin-right:8px">${i + 1}.</span>${escapeHtml(opt)}</button>`;
  }).join("");
  return (
    `<div class="gate-card plan saved-ask-card">` +
    `<div class="gate-title">${escapeHtml(t("gate_ask_title"))}</div>` +
    `<div class="md">${renderMarkdown(parsed.question)}</div>` +
    (opts ? `<div style="display:flex;flex-direction:column;gap:6px">${opts}</div>` : "") +
    `<div class="gate-actions">` +
    `<input class="gate-note-input" style="flex:1" placeholder="${escapeHtml(t("gate_ask_placeholder"))}" data-saved-ask-input="1">` +
    `<button type="button" class="btn primary" data-saved-ask-submit="1">${escapeHtml(t("btn_send"))}</button>` +
    `</div></div>`
  );
}

function _renderSystemNote(text, images) {
  const raw = String(text || "");
  const imgsHtml = (images || []).length
    ? `<div class="note-imgs">${images.map((u) => `<img src="${escapeHtml(u)}" data-action="lightbox" alt="tool image">`).join("")}</div>`
    : "";
  const m = raw.match(/^\s*\[Almond,\s*not the user\]\s*([\s\S]*)$/i);
  if (!m) {
    return `<div class="msg-system-note">${escapeHtml(raw)}${imgsHtml}</div>`;
  }
  const body = (m[1] || "").trim();
  const badge = `<span class="note-badge">${escapeHtml(t("note_system_badge"))}</span>`;

  const viewMatch = body.match(/^The picture\(s\)\s+view_image\s+read:\s*(.+)$/i);
  if (viewMatch) {
    const paths = viewMatch[1].split(/,\s*/).map((p) => p.trim()).filter(Boolean);
    const chips = paths.map((p) => {
      const base = p.split(/[\\/]/).pop() || p;
      return `<span class="note-file-chip" title="${escapeHtml(p)}">${escapeHtml(base)}</span>`;
    }).join("");
    return (
      `<div class="msg-system-note is-meta">` +
      `<div class="note-head">${badge}<span>${escapeHtml(t("note_view_image"))}</span></div>` +
      (chips ? `<div class="note-file-list">${chips}</div>` : "") +
      `${imgsHtml}</div>`
    );
  }

  if (/^The screen now:\s*an earlier screenshot,\s*removed to save context/i.test(body)) {
    return `<div class="msg-system-note is-meta"><div class="note-head">${badge}<span>${escapeHtml(t("note_screen_pruned"))}</span></div>${imgsHtml}</div>`;
  }
  if (/^The screen now\b/i.test(body)) {
    return `<div class="msg-system-note is-meta"><div class="note-head">${badge}<span>${escapeHtml(t("note_screen"))}</span></div>${imgsHtml}</div>`;
  }
  if (/^Earlier turns of this conversation\b/i.test(body)) {
    return `<div class="msg-system-note is-meta"><div class="note-head">${badge}<span>${escapeHtml(t("note_recalled"))}</span></div>${imgsHtml}</div>`;
  }
  return `<div class="msg-system-note is-meta"><div class="note-head">${badge}<span>${escapeHtml(body)}</span></div>${imgsHtml}</div>`;
}

export function renderMessageList(messages, { showThinking = false, verbose = false, hasTts = false, allowSavedAsk = true, scope = "live" } = {}) {
  const isArchiveScope = scope === "archived";
  const scopeAttr = isArchiveScope ? ` data-msg-scope="archived"` : "";
  const toolResults = new Map();
  const toolElapsed = new Map();
  for (const m of messages) {
    if (m.role === "tool" && m.tool_call_id) {
      toolResults.set(m.tool_call_id, m.text || "");
      if (m.elapsed != null && Number.isFinite(Number(m.elapsed))) {
        toolElapsed.set(m.tool_call_id, Number(m.elapsed));
      }
    }
  }

  let lastUserIdx = -1;
  let lastAsstIdx = -1;
  let lastNonToolIdx = -1;
  messages.forEach((m, idx) => {
    if (m.role !== "tool") lastNonToolIdx = idx;
    if (m.role === "user" && !m.is_note && !m.is_compact) lastUserIdx = idx;
    if (m.role === "assistant" && (m.text || m.reasoning)) lastAsstIdx = idx;
  });

  const html = [];
  messages.forEach((m, idx) => {
    if (m.role === "tool") return;
    const isArchived = isArchiveScope || Boolean(m.archived);
    const archivedCls = isArchived ? " is-archived" : "";

    if (m.role === "_compacted") {
      html.push(`<div class="msg-compact-divider">${escapeHtml(t("compacted_conv", { when: m.when || "" }).trim())}</div>`);
      return;
    }

    if (m.is_compact) {
      html.push(
        `<div class="msg-compact-divider">${escapeHtml(t("summary_kept"))}</div>` +
        `<div class="msg-system-note${archivedCls}">${escapeHtml(m.text)}</div>`
      );
      return;
    }

    if (m.is_note) {
      html.push(_renderSystemNote(m.text, m.images));
      return;
    }

    if (m.role === "user") {
      const imgsHtml = m.images?.length
        ? `<div class="msg-user-imgs">${m.images.map((u) => `<img src="${escapeHtml(u)}" data-action="lightbox" alt="attached">`).join("")}</div>`
        : "";
      const omittedPill = m.archived_image_count
        ? `<div class="archived-img-pill">${escapeHtml(t("archived_imgs_omitted", { n: m.archived_image_count }))}</div>`
        : "";
      const actions = isArchived
        ? `<div class="msg-actions">` +
          `<button class="msg-action-btn" data-action="copy-text" data-msg-idx="${idx}"${scopeAttr}>${escapeHtml(t("act_copy"))}</button>` +
          `</div>`
        : idx === lastUserIdx
        ? `<div class="msg-actions">` +
          `<button class="msg-action-btn" data-action="edit-last" title="${escapeHtml(t("act_edit_tip"))}">${escapeHtml(t("act_edit"))}</button>` +
          `<button class="msg-action-btn" data-action="retry-last" title="${escapeHtml(t("act_retry_tip"))}">${escapeHtml(t("act_retry"))}</button>` +
          `<button class="msg-action-btn" data-action="undo-last" title="${escapeHtml(t("act_undo_tip"))}">${escapeHtml(t("act_undo"))}</button>` +
          `<button class="msg-action-btn" data-action="copy-text" data-msg-idx="${idx}"${scopeAttr}>${escapeHtml(t("act_copy"))}</button>` +
          `</div>`
        : `<div class="msg-actions">` +
          `<button class="msg-action-btn" data-action="edit-at" data-msg-idx="${idx}" title="${escapeHtml(t("act_edit_from_tip"))}">${escapeHtml(t("act_edit"))}</button>` +
          `<button class="msg-action-btn" data-action="copy-text" data-msg-idx="${idx}"${scopeAttr}>${escapeHtml(t("act_copy"))}</button>` +
          `</div>`;
      html.push(
        `<div class="msg msg-user${archivedCls}">` +
        `<div class="msg-bubble">${imgsHtml}${omittedPill}${renderUserText(m.text)}</div>` +
        `${actions}` +
        `</div>`
      );
      return;
    }

    if (m.role === "assistant") {
      const isLast = !isArchived && idx === lastAsstIdx;
      const head =
        `<div class="msg-head">` +
        `<span class="msg-model-tag">${escapeHtml(m.model || "assistant")}</span>` +
        (m.time ? `<span>${escapeHtml(m.time)}</span>` : "") +
        (m.elapsed != null && Number.isFinite(Number(m.elapsed))
          ? `<span class="msg-elapsed">· ${escapeHtml(fmtDuration(m.elapsed))}</span>`
          : "") +
        `</div>`;
      const think = m.reasoning
        ? renderThinkingBox(m.reasoning, { open: showThinking && verbose })
        : "";
      const body = m.text ? `<div class="msg-body">${renderMarkdown(m.text)}</div>` : "";
      const tools = (m.tool_calls || []).map((tc) => {
        const res = toolResults.has(tc.id) ? toolResults.get(tc.id) : null;
        const elapsed = toolElapsed.has(tc.id) ? toolElapsed.get(tc.id) : null;
        if (tc.name === "ask_user") {
          const parsed = _parseAskUserArgs(tc.args);
          if (!isArchived && allowSavedAsk && idx === lastNonToolIdx && _isUnansweredAskResult(res) && parsed.question) {
            return renderSavedAskCard(parsed);
          }
          const isErr = typeof res === "string" && (res.startsWith("error:") || res.startsWith("denied"));
          return renderToolCard({
            ...tc,
            detail: parsed.question || tc.detail,
            output: res,
            is_error: isErr,
            done: res !== null,
            open: verbose,
            elapsed,
          });
        }
        const isErr = typeof res === "string" && (res.startsWith("error:") || res.startsWith("denied"));
        return renderToolCard({
          ...tc,
          output: res,
          is_error: isErr,
          done: res !== null,
          open: verbose,
          elapsed,
        });
      }).join("");

      const hasCode = Boolean(m.text?.includes("```"));
      const actions = (m.text || m.reasoning)
        ? `<div class="msg-footer"><div class="msg-actions" style="opacity:${isLast ? 1 : ""}">` +
          `<button class="msg-action-btn" data-action="copy-text" data-msg-idx="${idx}"${scopeAttr}>${escapeHtml(t("act_copy"))}</button>` +
          (hasCode ? `<button class="msg-action-btn" data-action="copy-code" data-msg-idx="${idx}"${scopeAttr}>${escapeHtml(t("act_copy_code"))}</button>` : "") +
          (!isArchived && hasTts && m.text ? `<button class="msg-action-btn" data-action="speak-msg" data-msg-idx="${idx}">🔊 ${escapeHtml(t("act_speak"))}</button>` : "") +
          `</div></div>`
        : "";

      html.push(
        `<div class="msg msg-assistant${isLast ? " last" : ""}${archivedCls}">` +
        `${head}${think}${body}${tools}${actions}` +
        `</div>`
      );
    }
  });
  return html.join("");
}

export function renderArchivedSection(archived, { expanded = true, loading = false, showThinking = false, verbose = false } = {}) {
  const msgs = archived?.messages || [];
  if (!msgs.length && !loading) return "";
  const count = Number(archived?.compacted_count || 0);
  const imgCount = Number(archived?.image_count || 0);
  const imgBtn = imgCount > 0 && !archived?.include_images
    ? `<button class="btn sm" type="button" data-action="load-archived-images">${escapeHtml(t("archived_load_imgs", { n: imgCount }))}</button>`
    : "";
  const toggleBtn = msgs.length
    ? `<button class="btn sm" type="button" data-action="toggle-archived">${escapeHtml(t(expanded ? "archived_hide" : "archived_show"))}</button>`
    : "";
  const label = loading && !msgs.length
    ? t("archived_loading")
    : t("archived_banner", { n: count || 1 });
  const body = expanded && msgs.length
    ? `<div class="archived-list">${renderMessageList(msgs, { showThinking, verbose, hasTts: false, allowSavedAsk: false, scope: "archived" })}</div>`
    : "";
  return (
    `<div class="archived-wrap">` +
    `<div class="archived-bar">` +
    `<span class="archived-bar-label">${escapeHtml(label)}</span>` +
    `<span class="archived-bar-actions">${imgBtn}${toggleBtn}</span>` +
    `</div>` +
    `${body}` +
    `</div>`
  );
}

export function formatStreamPhase(raw) {
  if (!raw) return "";
  if (raw === "compacting") return t("phase_compacting");
  return raw;
}

export function renderBusyBanner(label, model = "") {
  const keyMap = {
    compacting: "busy_compacting",
    loading: "busy_loading",
    restarting: "busy_restarting",
  };
  const text = keyMap[label] ? t(keyMap[label]) : (label || t("stream_working"));
  const badge = label === "compacting" ? t("phase_compacting") : "";
  return (
    `<div class="msg msg-assistant" id="busy-banner" data-busy-label="${escapeHtml(label || "")}">` +
    `<div class="msg-head">` +
    `<span class="spinner" style="width:11px;height:11px;color:var(--accent)"></span>` +
    (model ? `<span class="msg-model-tag">${escapeHtml(model)}</span>` : "") +
    (badge ? `<span class="msg-phase-tag">${escapeHtml(badge)}</span>` : "") +
    `<span class="dim">${escapeHtml(text)}</span>` +
    `</div></div>`
  );
}

export function renderStreamingDraft(stream, liveTools, { showThinking = false } = {}) {
  if (!stream && !liveTools?.length) return "";
  const phase = formatStreamPhase(stream?.orch_phase || "");
  const reasoning = stream?.reasoning || "";
  const content = stream?.content || "";
  const toolNote = stream?.toolNote || (!reasoning && !content && !liveTools?.length
    ? (stream?.is_compact ? t("busy_compacting") : t("stream_working"))
    : "");
  const head =
    `<div class="msg-head">` +
    `<span class="spinner" style="width:11px;height:11px;color:var(--accent)"></span>` +
    `<span class="msg-model-tag" id="stream-model">${escapeHtml(stream?.model || "assistant")}</span>` +
    `<span class="msg-phase-tag ${phase ? "" : "hidden"}" id="stream-phase">${escapeHtml(phase)}</span>` +
    `<span class="dim ${toolNote ? "" : "hidden"}" id="stream-tool-note">${escapeHtml(toolNote)}</span>` +
    `</div>`;
  const thinkLabel = reasoning ? t("thinking_stream", { tok: fmtTok(reasoning.length / 4) }) : "";
  const think =
    `<div class="think-box ${showThinking ? "open" : ""} ${reasoning ? "" : "hidden"}" id="stream-think-box">` +
    `<button class="think-toggle" type="button" data-action="toggle-think">` +
    `<span class="chev">▸</span><span id="stream-think-label">${escapeHtml(thinkLabel)}</span>` +
    `</button>` +
    `<div class="think-content" id="stream-think-content">${escapeHtml(reasoning.trimStart())}</div>` +
    `</div>`;
  const body = `<div class="msg-body ${content ? "" : "hidden"}" id="stream-body">${content ? renderMarkdown(content) : ""}</div>`;
  const tools = `<div class="chat-slot" id="stream-live-tools">${(liveTools || []).map((tItem) => renderToolCard(tItem)).join("")}</div>`;
  return `<div class="msg msg-assistant" id="streaming-draft">${head}${think}${body}${tools}</div>`;
}

export function renderGateCard(g) {
  const gid = escapeHtml(g.gate_id);

  if (g.gate_type === "approval") {
    const scopeHint = g.outside
      ? t("gate_always_path")
      : g.name === "gui"
        ? t("gate_always_gui")
        : g.name === "free_gpu"
          ? t("gate_always_free_gpu")
          : t("gate_always_tool", { name: g.name });
    const isDiff = g.preview && (g.name === "write_file" || g.name === "edit_file" || /^---\s/m.test(g.preview));
    const previewHtml = g.preview
      ? isDiff
        ? `<div class="gate-preview">${renderUnifiedDiff(g.preview)}</div>`
        : `<pre class="gate-preview gate-code">${escapeHtml(g.preview)}</pre>`
      : "";
    return (
      `<div class="gate-card ${g.outside ? "outside" : ""}" data-gate-id="${gid}">` +
      `<div class="gate-title">` +
      `<span>${escapeHtml(t("gate_approval_title"))} <span class="mono">${escapeHtml(g.name)}</span></span>` +
      (g.outside ? `<span class="tool-badge" style="color:var(--danger);background:var(--danger-soft)">${escapeHtml(t("gate_outside"))}</span>` : "") +
      `</div>` +
      `<div class="gate-what">${escapeHtml(g.what)}</div>` +
      `${previewHtml}` +
      `<div class="gate-actions">` +
      `<button class="btn ok" data-gate-act="y" data-gate-id="${gid}">${escapeHtml(t("gate_allow"))}</button>` +
      `<button class="btn" data-gate-act="a" data-gate-id="${gid}">${escapeHtml(scopeHint)}</button>` +
      `<button class="btn danger" data-gate-act="n" data-gate-id="${gid}">${escapeHtml(t("gate_deny"))}</button>` +
      `</div></div>`
    );
  }

  if (g.gate_type === "ask_user") {
    const opts = (g.options || []).map((opt, i) => {
      const val = (g.values && g.values[i]) || opt;
      return `<button class="ask-opt-btn" data-gate-ask-val="${escapeHtml(val)}" data-gate-id="${gid}">` +
        `<span class="mono" style="color:var(--accent);margin-right:8px">${i + 1}.</span>${escapeHtml(opt)}</button>`;
    }).join("");
    return (
      `<div class="gate-card plan" data-gate-id="${gid}">` +
      `<div class="gate-title">${escapeHtml(t("gate_ask_title"))}</div>` +
      `<div class="md">${renderMarkdown(g.question || "")}</div>` +
      (opts ? `<div style="display:flex;flex-direction:column;gap:6px">${opts}</div>` : "") +
      `<div class="gate-actions">` +
      `<input class="gate-note-input" style="flex:1" placeholder="${escapeHtml(t("gate_ask_placeholder"))}" data-gate-input="${gid}">` +
      `<button class="btn primary" data-gate-ask-submit="${gid}">${escapeHtml(t("btn_send"))}</button>` +
      `</div></div>`
    );
  }

  if (g.gate_type === "plan") {
    return (
      `<div class="gate-card plan" data-gate-id="${gid}">` +
      `<div class="gate-title">${escapeHtml(t("gate_plan_title"))}</div>` +
      `<input class="gate-note-input" placeholder="${escapeHtml(t("gate_plan_notes"))}" data-gate-input="${gid}">` +
      `<div class="gate-actions">` +
      `<button class="btn primary" data-gate-act="y" data-gate-id="${gid}">${escapeHtml(t("gate_plan_approve"))}</button>` +
      (g.executor_id ? `<button class="btn purple" data-gate-act="e" data-gate-id="${gid}">${escapeHtml(t("gate_plan_exec_with", { id: g.executor_id }))}</button>` : "") +
      `<button class="btn" data-gate-act="n" data-gate-id="${gid}">${escapeHtml(t("gate_plan_revise"))}</button>` +
      `<button class="btn danger" data-gate-act="o" data-gate-id="${gid}">${escapeHtml(t("gate_plan_exit"))}</button>` +
      `</div></div>`
    );
  }

  if (g.gate_type === "orch_approve") {
    const eid = g.executor_id || "executor";
    return (
      `<div class="gate-card orch" data-gate-id="${gid}">` +
      `<div class="gate-title">${escapeHtml(t("gate_orch_approve_title", { id: eid }))}</div>` +
      `<input class="gate-note-input" placeholder="${escapeHtml(t("gate_plan_notes"))}" data-gate-input="${gid}">` +
      `<div class="gate-actions">` +
      `<button class="btn primary" data-gate-act="y" data-gate-id="${gid}">${escapeHtml(t("gate_orch_exec_with", { id: eid }))}</button>` +
      `<button class="btn" data-gate-act="s" data-gate-id="${gid}">${escapeHtml(t("gate_orch_same"))}</button>` +
      `<button class="btn" data-gate-act="n" data-gate-id="${gid}">${escapeHtml(t("gate_orch_revise"))}</button>` +
      `<button class="btn danger" data-gate-act="o" data-gate-id="${gid}">${escapeHtml(t("btn_stop"))}</button>` +
      `</div></div>`
    );
  }

  if (g.gate_type === "orch_handback") {
    const hb = g.hand_back || {};
    return (
      `<div class="gate-card orch" data-gate-id="${gid}">` +
      `<div class="gate-title">${escapeHtml(t("gate_orch_handback_title", { id: g.planner_id || "planner" }))}</div>` +
      `<div class="gate-what">${escapeHtml(t("reason_label"))} ${escapeHtml(g.reason || hb.reason || "blocked")}` +
      (hb.completed ? `\n${escapeHtml(t("completed_label"))} ${escapeHtml(hb.completed)}` : "") +
      (hb.remaining ? `\n${escapeHtml(t("remaining_label"))} ${escapeHtml(hb.remaining)}` : "") +
      `</div>` +
      `<div class="gate-actions">` +
      `<button class="btn purple" data-gate-act="y" data-gate-id="${gid}">${escapeHtml(t("gate_orch_return"))}</button>` +
      `<button class="btn" data-gate-act="n" data-gate-id="${gid}">${escapeHtml(t("gate_orch_stop_here"))}</button>` +
      `</div></div>`
    );
  }

  if (g.gate_type === "orch_review") {
    return (
      `<div class="gate-card orch" data-gate-id="${gid}">` +
      `<div class="gate-title">${escapeHtml(t("gate_orch_review_title", { status: g.status || "done", id: g.planner_id || "planner" }))}</div>` +
      `<div class="gate-actions">` +
      `<button class="btn purple" data-gate-act="y" data-gate-id="${gid}">${escapeHtml(t("gate_orch_review_btn"))}</button>` +
      `<button class="btn" data-gate-act="n" data-gate-id="${gid}">${escapeHtml(t("gate_orch_accept_btn"))}</button>` +
      `</div></div>`
    );
  }

  return "";
}
