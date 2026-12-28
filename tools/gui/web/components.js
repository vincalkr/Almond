// tools/gui/web/components.js — Pure HTML component builders for chat stream, gates, tools, and sparklines.

import { escapeHtml, renderMarkdown, renderUnifiedDiff } from "./markdown.js";
import { fmtTok } from "./store.js";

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

export function renderToolCard({ id, name, args, label, detail, is_gui, output, is_error, done = true, open = false }) {
  const cls = ["tool-card", is_gui ? "gui" : "", is_error ? "error" : "", open ? "open" : ""].filter(Boolean).join(" ");
  const badgeText = is_gui ? "🖥 computer use" : (label || name);
  const statusHtml = !done
    ? `<span class="tool-status"><span class="spinner" style="display:inline-block;width:11px;height:11px;vertical-align:-2px"></span> running</span>`
    : is_error
      ? `<span class="tool-status err">error</span>`
      : `<span class="tool-status ok">done</span>`;
  const argsStr = typeof args === "string" ? args : JSON.stringify(args ?? {}, null, 2);
  const outBlock = output != null
    ? `<div class="tool-section-label">Output</div><div>${escapeHtml(output)}</div>`
    : "";
  return (
    `<div class="${cls}" data-tool-id="${escapeHtml(id || "")}">` +
    `<button class="tool-head" type="button" data-action="toggle-tool">` +
    `<span class="tool-badge">${escapeHtml(badgeText)}</span>` +
    `<span class="tool-detail">${escapeHtml(detail || name)}</span>` +
    `${statusHtml}` +
    `</button>` +
    `<div class="tool-body">` +
    `<div class="tool-section-label">Arguments (${escapeHtml(name)})</div>` +
    `<div>${escapeHtml(argsStr)}</div>` +
    `${outBlock}` +
    `</div></div>`
  );
}

export function renderThinkingBox(text, { open = false, streaming = false } = {}) {
  if (!text) return "";
  const lines = text.split("\n").length;
  const label = streaming
    ? `Thinking… (${fmtTok(text.length / 4)} tok)`
    : `Thought process (${lines} line${lines === 1 ? "" : "s"})`;
  return (
    `<div class="think-box ${open ? "open" : ""}">` +
    `<button class="think-toggle" type="button" data-action="toggle-think">` +
    `<span class="chev">▸</span><span>${escapeHtml(label)}</span>` +
    `</button>` +
    `<div class="think-content">${escapeHtml(text.trim())}</div>` +
    `</div>`
  );
}

export function renderMessageList(messages, { showThinking = true, verbose = false, hasTts = false } = {}) {
  const toolResults = new Map();
  for (const m of messages) {
    if (m.role === "tool" && m.tool_call_id) {
      toolResults.set(m.tool_call_id, m.text || "");
    }
  }

  let lastUserIdx = -1;
  let lastAsstIdx = -1;
  messages.forEach((m, idx) => {
    if (m.role === "user" && !m.is_note && !m.is_compact) lastUserIdx = idx;
    if (m.role === "assistant" && (m.text || m.reasoning)) lastAsstIdx = idx;
  });

  const html = [];
  messages.forEach((m, idx) => {
    if (m.role === "tool") return;

    if (m.role === "_compacted") {
      html.push(`<div class="msg-compact-divider">Compacted conversation ${escapeHtml(m.when || "")}</div>`);
      return;
    }

    if (m.is_compact) {
      html.push(
        `<div class="msg-compact-divider">Summary kept in context</div>` +
        `<div class="msg-system-note">${escapeHtml(m.text)}</div>`
      );
      return;
    }

    if (m.is_note) {
      const imgs = (m.images || []).map((u) =>
        `<img src="${escapeHtml(u)}" data-action="lightbox" alt="tool image" style="max-width:260px;max-height:180px;border-radius:8px;border:1px solid var(--border);cursor:zoom-in">`
      ).join("");
      html.push(
        `<div class="msg-system-note">${escapeHtml(m.text)}${imgs ? `<div style="margin-top:8px;display:flex;gap:8px;flex-wrap:wrap">${imgs}</div>` : ""}</div>`
      );
      return;
    }

    if (m.role === "user") {
      const imgsHtml = m.images?.length
        ? `<div class="msg-user-imgs">${m.images.map((u) => `<img src="${escapeHtml(u)}" data-action="lightbox" alt="attached">`).join("")}</div>`
        : "";
      const actions = idx === lastUserIdx
        ? `<div class="msg-actions">` +
          `<button class="msg-action-btn" data-action="edit-last" title="Edit and resend">Edit</button>` +
          `<button class="msg-action-btn" data-action="retry-last" title="Retry last turn">Retry</button>` +
          `<button class="msg-action-btn" data-action="undo-last" title="Remove last exchange">Undo</button>` +
          `<button class="msg-action-btn" data-action="copy-text" data-msg-idx="${idx}">Copy</button>` +
          `</div>`
        : `<div class="msg-actions"><button class="msg-action-btn" data-action="copy-text" data-msg-idx="${idx}">Copy</button></div>`;
      html.push(
        `<div class="msg msg-user">` +
        `<div class="msg-bubble">${imgsHtml}${escapeHtml(m.text)}</div>` +
        `${actions}` +
        `</div>`
      );
      return;
    }

    if (m.role === "assistant") {
      const isLast = idx === lastAsstIdx;
      const head =
        `<div class="msg-head">` +
        `<span class="msg-model-tag">${escapeHtml(m.model || "assistant")}</span>` +
        (m.time ? `<span>${escapeHtml(m.time)}</span>` : "") +
        `</div>`;
      const think = m.reasoning
        ? renderThinkingBox(m.reasoning, { open: showThinking && verbose })
        : "";
      const body = m.text ? `<div class="msg-body">${renderMarkdown(m.text)}</div>` : "";
      const tools = (m.tool_calls || []).map((tc) => {
        const res = toolResults.has(tc.id) ? toolResults.get(tc.id) : null;
        const isErr = typeof res === "string" && (res.startsWith("error:") || res.startsWith("denied"));
        return renderToolCard({
          ...tc,
          output: res,
          is_error: isErr,
          done: res !== null,
          open: verbose,
        });
      }).join("");

      const hasCode = Boolean(m.text?.includes("```"));
      const actions = (m.text || m.reasoning)
        ? `<div class="msg-footer"><div class="msg-actions" style="opacity:${isLast ? 1 : ""}">` +
          `<button class="msg-action-btn" data-action="copy-text" data-msg-idx="${idx}">Copy</button>` +
          (hasCode ? `<button class="msg-action-btn" data-action="copy-code" data-msg-idx="${idx}">Copy code</button>` : "") +
          (hasTts && m.text ? `<button class="msg-action-btn" data-action="speak-msg" data-msg-idx="${idx}">🔊 Speak</button>` : "") +
          `</div></div>`
        : "";

      html.push(
        `<div class="msg msg-assistant ${isLast ? "last" : ""}">` +
        `${head}${think}${body}${tools}${actions}` +
        `</div>`
      );
    }
  });
  return html.join("");
}

export function renderStreamingDraft(stream, liveTools, { showThinking = true } = {}) {
  if (!stream && !liveTools?.length) return "";
  const phaseTag = stream?.orch_phase ? `<span class="msg-phase-tag">${escapeHtml(stream.orch_phase)}</span>` : "";
  const head =
    `<div class="msg-head">` +
    `<span class="spinner" style="width:11px;height:11px;color:var(--accent)"></span>` +
    `<span class="msg-model-tag">${escapeHtml(stream?.model || "assistant")}</span>` +
    `${phaseTag}` +
    (stream?.toolNote ? `<span class="dim">${escapeHtml(stream.toolNote)}</span>` : "") +
    `</div>`;
  const think = stream?.reasoning
    ? renderThinkingBox(stream.reasoning, { open: showThinking, streaming: true })
    : "";
  const body = stream?.content
    ? `<div class="msg-body">${renderMarkdown(stream.content)}</div>`
    : "";
  const tools = (liveTools || []).map((t) => renderToolCard(t)).join("");
  return `<div class="msg msg-assistant" id="streaming-draft">${head}${think}${body}${tools}</div>`;
}

export function renderGateCard(g) {
  const gid = escapeHtml(g.gate_id);

  if (g.gate_type === "approval") {
    const scopeHint = g.outside
      ? "Always (only this path)"
      : g.name === "gui"
        ? "Always (all computer-use)"
        : g.name === "free_gpu"
          ? "Always (free GPU)"
          : `Always (${g.name})`;
    const diffHtml = g.preview
      ? `<div class="gate-preview">${renderUnifiedDiff(g.preview)}</div>`
      : "";
    return (
      `<div class="gate-card ${g.outside ? "outside" : ""}" data-gate-id="${gid}">` +
      `<div class="gate-title">` +
      `<span>Approval required · <span class="mono">${escapeHtml(g.name)}</span></span>` +
      (g.outside ? `<span class="tool-badge" style="color:var(--danger);background:var(--danger-soft)">Outside workspace</span>` : "") +
      `</div>` +
      `<div class="gate-what">${escapeHtml(g.what)}</div>` +
      `${diffHtml}` +
      `<div class="gate-actions">` +
      `<button class="btn ok" data-gate-act="y" data-gate-id="${gid}">Allow</button>` +
      `<button class="btn" data-gate-act="a" data-gate-id="${gid}">${escapeHtml(scopeHint)}</button>` +
      `<button class="btn danger" data-gate-act="n" data-gate-id="${gid}">Deny</button>` +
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
      `<div class="gate-title">Question from agent</div>` +
      `<div class="md">${renderMarkdown(g.question || "")}</div>` +
      (opts ? `<div style="display:flex;flex-direction:column;gap:6px">${opts}</div>` : "") +
      `<div class="gate-actions">` +
      `<input class="gate-note-input" style="flex:1" placeholder="Type your answer…" data-gate-input="${gid}">` +
      `<button class="btn primary" data-gate-ask-submit="${gid}">Send</button>` +
      `</div></div>`
    );
  }

  if (g.gate_type === "plan") {
    return (
      `<div class="gate-card plan" data-gate-id="${gid}">` +
      `<div class="gate-title">Plan ready — carry out the plan?</div>` +
      `<input class="gate-note-input" placeholder="Optional notes to revise the plan…" data-gate-input="${gid}">` +
      `<div class="gate-actions">` +
      `<button class="btn primary" data-gate-act="y" data-gate-id="${gid}">Approve & Execute</button>` +
      (g.executor_id ? `<button class="btn purple" data-gate-act="e" data-gate-id="${gid}">Execute with ${escapeHtml(g.executor_id)}</button>` : "") +
      `<button class="btn" data-gate-act="n" data-gate-id="${gid}">Revise with Notes</button>` +
      `<button class="btn danger" data-gate-act="o" data-gate-id="${gid}">Exit Plan Mode</button>` +
      `</div></div>`
    );
  }

  if (g.gate_type === "orch_approve") {
    return (
      `<div class="gate-card orch" data-gate-id="${gid}">` +
      `<div class="gate-title">Orchestrator · Approve plan for ${escapeHtml(g.executor_id || "executor")}?</div>` +
      `<input class="gate-note-input" placeholder="Optional notes to revise the plan…" data-gate-input="${gid}">` +
      `<div class="gate-actions">` +
      `<button class="btn primary" data-gate-act="y" data-gate-id="${gid}">Execute with ${escapeHtml(g.executor_id || "executor")}</button>` +
      `<button class="btn" data-gate-act="s" data-gate-id="${gid}">Run on Planner</button>` +
      `<button class="btn" data-gate-act="n" data-gate-id="${gid}">Revise Plan</button>` +
      `<button class="btn danger" data-gate-act="o" data-gate-id="${gid}">Stop</button>` +
      `</div></div>`
    );
  }

  if (g.gate_type === "orch_handback") {
    const hb = g.hand_back || {};
    return (
      `<div class="gate-card orch" data-gate-id="${gid}">` +
      `<div class="gate-title">Executor handed back · Return to ${escapeHtml(g.planner_id || "planner")}?</div>` +
      `<div class="gate-what">Reason: ${escapeHtml(g.reason || hb.reason || "blocked")}` +
      (hb.completed ? `\nCompleted: ${escapeHtml(hb.completed)}` : "") +
      (hb.remaining ? `\nRemaining: ${escapeHtml(hb.remaining)}` : "") +
      `</div>` +
      `<div class="gate-actions">` +
      `<button class="btn purple" data-gate-act="y" data-gate-id="${gid}">Return to Planner & Re-plan</button>` +
      `<button class="btn" data-gate-act="n" data-gate-id="${gid}">Stop Here</button>` +
      `</div></div>`
    );
  }

  if (g.gate_type === "orch_review") {
    return (
      `<div class="gate-card orch" data-gate-id="${gid}">` +
      `<div class="gate-title">Execution finished (${escapeHtml(g.status || "done")}) · Review with ${escapeHtml(g.planner_id || "planner")}?</div>` +
      `<div class="gate-actions">` +
      `<button class="btn purple" data-gate-act="y" data-gate-id="${gid}">Review with Planner</button>` +
      `<button class="btn" data-gate-act="n" data-gate-id="${gid}">Accept & Finish</button>` +
      `</div></div>`
    );
  }

  return "";
}
