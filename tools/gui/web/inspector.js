// tools/gui/web/inspector.js — Right Inspector tab renderers (Monitor, Agent, Orchestrator, Diff/History, Tasks/Docs/Settings).

import { escapeHtml, renderUnifiedDiff } from "./markdown.js";
import { renderSparkline } from "./components.js";
import { fmtNum, fmtTok } from "./store.js";

function toggleRow(label, sub, on, attr) {
  return (
    `<div class="toggle-row">` +
    `<div><div>${escapeHtml(label)}</div>${sub ? `<small>${escapeHtml(sub)}</small>` : ""}</div>` +
    `<button type="button" class="switch ${on ? "on" : ""}" ${attr} aria-pressed="${on ? "true" : "false"}"></button>` +
    `</div>`
  );
}

export function renderMonitorTab(store) {
  const s = store.snapshot;
  const payload = s.metrics;
  const m = payload?.metrics;
  const hist = s.metricsHistory;
  const server = s.server;

  if (!m) {
    const err = payload?.error ? ` (${escapeHtml(payload.error)})` : "";
    return (
      `<div class="panel-card"><div class="panel-title"><span>Server Monitor</span></div>` +
      `<div class="muted">Waiting for /metrics…${err}</div></div>`
    );
  }

  const live = m.live || {};
  const eng = m.engine || {};
  const hw = m.hardware || {};
  const sys = m.system || {};
  const cc = m.conversation_cache || {};
  const rawGpus = hw.gpus || m.gpus || [];
  const h2dPer = hw.gpu_h2d_mb || [];
  const state = live.state || "idle";

  const normStyle = "text-transform:none;letter-spacing:0;font-weight:600";
  let liveBadge = `<span class="dim" style="${normStyle}">${escapeHtml(state)}</span>`;
  if (state === "reading") {
    liveBadge = `<span style="color:var(--warn);${normStyle}">Reading ${fmtNum(live.prompt_read)} / ${fmtNum(live.prompt_total)}</span>`;
  } else if (state === "generating") {
    liveBadge = `<span style="color:var(--ok);${normStyle}">${fmtNum(live.tok_s, 1)} tok/s · ${fmtNum(live.generated)} tok</span>`;
  }

  let gpus = rawGpus;
  if (!gpus.length && (hw.gpu_mem_total || hw.gpu_util != null)) {
    gpus = [{
      name: hw.gpu_name || "RX 7900 XTX",
      util: hw.gpu_util ?? 0,
      mem_used: hw.gpu_mem_used ?? 0,
      mem_total: hw.gpu_mem_total ?? 1,
      temp: hw.gpu_temp,
      power: hw.gpu_power,
      power_limit: hw.gpu_power_limit,
      pcie: hw.gpu_pcie,
      h2d_mb_s: h2dPer[0] ?? hw.gpu_pcie_rx_mb,
    }];
  }

  const gpuCards = gpus.map((g, idx) => {
    const vramUsedGb = g.mem_used != null
      ? g.mem_used / 1e9
      : (g.vram_used_mib != null ? g.vram_used_mib / 1024 : (g.vram_used ? g.vram_used / 1e9 : 0));
    const vramTotGb = g.mem_total != null
      ? g.mem_total / 1e9
      : (g.vram_total_mib != null ? g.vram_total_mib / 1024 : (g.vram_total ? g.vram_total / 1e9 : 1));
    const vramPct = Math.min(100, (vramUsedGb / Math.max(0.1, vramTotGb)) * 100);
    const load = g.util ?? g.busy_pct ?? g.util_pct ?? 0;
    const temp = g.temp ?? g.temp_c;
    const power = g.power ?? g.power_w;
    const pwrLim = g.power_limit;
    const h2d = g.h2d_mb_s ?? g.pcie_h2d_mb_s ?? h2dPer[idx];
    const pcie = g.pcie && g.pcie.gen ? `Gen${g.pcie.gen} x${g.pcie.width}` : "";
    return (
      `<div class="panel-card">` +
      `<div class="panel-title"><span>GPU ${idx} · ${escapeHtml(g.name || "RX 7900 XTX")}</span><span class="mono" style="${normStyle}">${fmtNum(load, 0)}%</span></div>` +
      `<div class="stat-grid">` +
      `<div class="stat-box"><div class="stat-label">VRAM</div><div class="stat-val">${vramUsedGb.toFixed(1)} / ${vramTotGb.toFixed(1)}G</div></div>` +
      `<div class="stat-box"><div class="stat-label">Temp / Power</div><div class="stat-val">${temp != null ? fmtNum(temp, 0) + "°C" : "-"} · ${power != null ? fmtNum(power, 0) + "W" : "-"}${pwrLim ? `<span class="dim" style="font-size:11px">/${fmtNum(pwrLim, 0)}</span>` : ""}</div></div>` +
      `</div>` +
      `<div class="progress-bar ${vramPct > 90 ? "" : "ok"}"><div style="width:${vramPct.toFixed(1)}%"></div></div>` +
      renderSparkline(idx === 0 ? hist.gpu0 : hist.gpu1, idx === 0 ? "var(--ok)" : "var(--info)", 100) +
      ((pcie || h2d != null) ? `<div class="dim mono" style="font-size:11px;display:flex;justify-content:space-between"><span>${escapeHtml(pcie)}</span><span>${h2d != null ? `H2D ${fmtNum(h2d, 1)} MB/s` : ""}</span></div>` : "") +
      `</div>`
    );
  }).join("");

  const emap = m.expert_map || eng.expert_map;
  let emapHtml = "";
  if (emap && typeof emap === "object" && Object.keys(emap).length) {
    const entries = Object.entries(emap).map(([k, v]) => `<div class="stat-box"><div class="stat-label">${escapeHtml(k)}</div><div class="stat-val">${fmtNum(v)}</div></div>`).join("");
    emapHtml = `<div class="panel-card"><div class="panel-title"><span>Expert Placement</span></div><div class="stat-grid">${entries}</div></div>`;
  }

  const tokRows = (payload.tokens_rows || []).map((r) =>
    `<tr>` +
    `<td>${escapeHtml(r.label)}</td>` +
    `<td>${fmtTok(r.prompt_tokens)}</td>` +
    `<td>${r.cache_pct != null ? r.cache_pct + "%" : "-"}</td>` +
    `<td>${fmtTok(r.output)}</td>` +
    `<td>${r.decode_tok_s != null ? r.decode_tok_s : "-"}</td>` +
    `</tr>`
  ).join("");

  const reqRows = (m.requests || []).slice(0, 6).map((r) => {
    const pps = r.prompt_tok_s ?? ((r.prompt_read && r.prompt_ms) ? (r.prompt_read / (r.prompt_ms / 1000)) : null);
    return (
      `<tr>` +
      `<td>${fmtTok(r.prompt_tokens)}</td>` +
      `<td>${fmtTok(r.output_tokens)}</td>` +
      `<td>${pps ? fmtNum(pps, 0) : "-"}</td>` +
      `<td>${r.decode_tok_s ? fmtNum(r.decode_tok_s, 1) : "-"}</td>` +
      `</tr>`
    );
  }).join("");

  const cpuPct = hw.cpu ?? sys.cpu_pct;
  const ramUsed = hw.ram_used ?? sys.ram_used;
  const ramTotal = hw.ram_total ?? sys.ram_total;
  const diskRead = hw.disk_read_mb ?? sys.disk_read_mb_s;
  const diskWrite = hw.disk_write_mb;
  const ptMode = hw.power_tune?.mode;
  const kErr = m.errors?.kernel || {};
  const hwErrs = m.hw_errors?.count ?? (
    Number(kErr.gpu || 0) + Number(kErr.cpu || 0) + Number(kErr.ram || 0) + Number(kErr.disk || 0) + Number(m.errors?.nan || 0)
  );

  return (
    `<div class="panel-card">` +
    `<div class="panel-title"><span>Engine Live</span>${liveBadge}</div>` +
    `<div class="mono" style="font-size:12.5px;font-weight:600">${escapeHtml(eng.model || server?.model || "-")}</div>` +
    renderSparkline(hist.tok_s, "var(--accent)") +
    `<div class="stat-grid">` +
    `<div class="stat-box"><div class="stat-label">Expert Cache</div><div class="stat-val">${eng.expert_slots != null ? fmtNum(eng.expert_slots) : "-"}</div></div>` +
    `<div class="stat-box"><div class="stat-label">Conv Cache</div><div class="stat-val">${cc.requests ? `${cc.requests_reused}/${cc.requests}` : "-"}</div></div>` +
    `</div>` +
    `<div class="row-gap">` +
    `<button class="btn sm" data-action="forget-cache">Clear KV Cache</button>` +
    (server?.routed ? `<button class="btn sm" data-action="open-free-gpu">Free GPU (/free)</button>` : "") +
    `</div>` +
    `</div>` +
    gpuCards +
    `<div class="panel-card">` +
    `<div class="panel-title"><span>Host System</span><span class="mono">${hwErrs ? `<span style="color:var(--danger)">${hwErrs} HW err</span>` : "0 HW err"}</span></div>` +
    `<div class="stat-grid">` +
    `<div class="stat-box"><div class="stat-label">CPU</div><div class="stat-val">${cpuPct != null ? fmtNum(cpuPct, 1) + "%" : "-"}</div></div>` +
    `<div class="stat-box"><div class="stat-label">RAM</div><div class="stat-val">${ramUsed != null ? `${(ramUsed / 1e9).toFixed(1)}/${(ramTotal / 1e9).toFixed(0)}G` : "-"}</div></div>` +
    `</div>` +
    ((diskRead != null || ptMode) ? `<div class="dim mono" style="font-size:11px;display:flex;justify-content:space-between"><span>${diskRead != null ? `Disk R/W ${fmtNum(diskRead, 0)}/${fmtNum(diskWrite ?? 0, 0)} MB/s` : ""}</span><span>${ptMode ? `power: ${escapeHtml(ptMode)}` : ""}</span></div>` : "") +
    `</div>` +
    emapHtml +
    `<div class="panel-card">` +
    `<div class="panel-title"><span>Tokens (/tokens)</span></div>` +
    `<table class="kv-table"><thead><tr><th>Scope</th><th>Prompt</th><th>Hit</th><th>Out</th><th>tok/s</th></tr></thead><tbody>${tokRows}</tbody></table>` +
    `</div>` +
    (reqRows ? `<div class="panel-card"><div class="panel-title"><span>Recent Requests</span></div><table class="kv-table"><thead><tr><th>Prompt</th><th>Out</th><th>pp/s</th><th>tg/s</th></tr></thead><tbody>${reqRows}</tbody></table></div>` : "")
  );
}

export function renderAgentTab(store) {
  const s = store.snapshot.server;
  if (!s) return `<div class="muted">Loading…</div>`;
  const enabledTools = new Set(s.extra_tools || []);
  const toolChecks = (s.extra_tools_available || []).map((t) =>
    `<label class="check-item"><input type="checkbox" data-extra-tool="${escapeHtml(t)}" ${enabledTools.has(t) ? "checked" : ""}>${escapeHtml(t)}</label>`
  ).join("");
  const dirsHtml = (s.allowed_dirs || []).length
    ? s.allowed_dirs.map((d) => `<div class="mono" style="font-size:11.5px;color:var(--text-2);word-break:break-all">• ${escapeHtml(d)}</div>`).join("")
    : `<div class="dim" style="font-size:12px">None (only workspace CWD)</div>`;

  return (
    `<div class="panel-card">` +
    `<div class="panel-title"><span>Agent Controls</span></div>` +
    toggleRow("Agent Mode", "Files, shell commands, web & tools", s.agent, `data-setting-toggle="agent"`) +
    toggleRow("Auto-Approve (/auto-approve)", "Skip prompts inside workspace & /tmp", s.auto_approve, `data-setting-toggle="auto_approve"`) +
    toggleRow("Plan Mode (/plan)", "Read-only exploration until approved", s.plan, `data-setting-toggle="plan"`) +
    toggleRow("Long-Task Mode (/long)", "Up to 1,000 agent steps per turn", s.long_task, `data-setting-toggle="long_task"`) +
    toggleRow("Web Search & Fetch", "SearXNG / Tavily / DuckDuckGo", s.web, `data-setting-toggle="web"`) +
    toggleRow("Show Thinking", "Expand reasoning during stream", s.show_thinking, `data-setting-toggle="show_thinking"`) +
    toggleRow("Verbose Output", "Expand tool calls & full diffs", s.verbose, `data-setting-toggle="verbose"`) +
    toggleRow("Voice Replies (/voice)", "Read answers aloud automatically", s.voice, `data-setting-toggle="voice"`) +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>Computer Use (/gui)</span></div>` +
    toggleRow("Desktop Control", s.model_info?.images ? "Wayland portal + AT-SPI + MAI-UI" : "Requires a vision model", s.gui_use, `data-setting-toggle="gui_use"`) +
    (s.gui_agent_status ? `<div class="dim" style="font-size:11.5px">${escapeHtml(s.gui_agent_status)}</div>` : "") +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>Optional Tools (/tools)</span>` +
    `<div class="row-gap"><button class="btn sm" data-action="tools-all">All</button><button class="btn sm" data-action="tools-none">None</button></div>` +
    `</div>` +
    `<div class="check-grid">${toolChecks}</div>` +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>Goal Loop (/goal)</span></div>` +
    `<div class="field"><label>Active condition (GOAL: DONE)</label>` +
    `<input type="text" id="goal-input" value="${escapeHtml(s.goal || "")}" placeholder="e.g. all unit tests pass"></div>` +
    `<div class="row-gap">` +
    `<button class="btn sm primary" data-action="set-goal">Set Goal</button>` +
    (s.goal ? `<button class="btn sm danger" data-action="clear-goal">Clear</button>` : "") +
    `</div></div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>Outside Workspace Access</span></div>` +
    toggleRow("Allow /tmp", "Read & write temporary scripts", s.allow_tmp, `data-setting-toggle="allow_tmp"`) +
    dirsHtml +
    `<div class="row-gap">` +
    `<button class="btn sm" data-action="allow-dir-pick">+ Allow Folder</button>` +
    `<button class="btn sm" data-action="clear-allowed-dirs">Clear</button>` +
    `</div></div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>MCP Servers</span></div>` +
    `<div class="dim" style="font-size:12px">${s.mcp_names?.length ? escapeHtml(s.mcp_names.join(", ")) : "No MCP servers loaded"}</div>` +
    `<button class="btn sm" data-action="load-mcp-pick">Load MCP Config JSON…</button>` +
    `</div>`
  );
}

export function renderOrchTab(store) {
  const s = store.snapshot.server;
  if (!s) return `<div class="muted">Loading…</div>`;
  const o = s.orch || {};
  const modelOpts = (cur) => {
    const list = s.models || [];
    return `<option value="">-- select model --</option>` + list.map((m) =>
      `<option value="${escapeHtml(m.id)}" ${m.id === cur ? "selected" : ""}>${escapeHtml(m.id)}</option>`
    ).join("");
  };
  const levelsFor = (mid, cur) => {
    const found = (s.models || []).find((m) => m.id === mid);
    const lvls = found?.reasoning_levels || ["off", "low", "medium", "high", "max", "xhigh"];
    return `<option value="default" ${!cur ? "selected" : ""}>default</option>` +
      lvls.map((l) => `<option value="${escapeHtml(l)}" ${l === cur ? "selected" : ""}>${escapeHtml(l)}</option>`).join("");
  };

  const pUsage = o.usage_by_role?.planner || {};
  const eUsage = o.usage_by_role?.executor || {};

  return (
    `<div class="panel-card">` +
    `<div class="panel-title"><span>Planner / Executor Orchestrator</span>` +
    (o.phase ? `<span class="msg-phase-tag">${escapeHtml(o.phase)}</span>` : "") +
    `</div>` +
    (!s.routed ? `<div style="color:var(--warn);font-size:12px">Warning: connected to single-model server. Start with router (./almond serve) to switch models.</div>` : "") +
    toggleRow("Enable Orchestrator", "Plan read-only on large model, execute on fast model", o.enabled, `data-orch-toggle="enabled"`) +
    `<div class="field"><label>Planner Model</label><select data-orch-field="planner">${modelOpts(o.planner)}</select></div>` +
    `<div class="field"><label>Planner Thinking</label><select data-orch-field="planner_think">${levelsFor(o.planner, o.planner_think)}</select></div>` +
    `<div class="field"><label>Executor Model</label><select data-orch-field="executor">${modelOpts(o.executor)}</select></div>` +
    `<div class="field"><label>Executor Thinking</label><select data-orch-field="executor_think">${levelsFor(o.executor, o.executor_think)}</select></div>` +
    toggleRow("Automatic Mode (--orch-auto)", "Execute plans & re-plan on hand_back without prompts", o.auto, `data-orch-toggle="auto"`) +
    `<div class="stat-grid">` +
    `<div class="field"><label>Review Policy</label><select data-orch-field="review">` +
    ["ask", "always", "never"].map((r) => `<option value="${r}" ${o.review === r ? "selected" : ""}>${r}</option>`).join("") +
    `</select></div>` +
    `<div class="field"><label>Max Rounds (1–10)</label><input type="number" min="1" max="10" value="${o.max_rounds || 3}" data-orch-field="max_rounds"></div>` +
    `</div>` +
    `<button class="btn primary" data-action="orch-save">Save Defaults (local/orchestrator.json)</button>` +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>Usage by Role</span></div>` +
    `<table class="kv-table"><thead><tr><th>Role</th><th>Req</th><th>Prompt</th><th>Out</th></tr></thead><tbody>` +
    `<tr><td>Planner</td><td>${pUsage.requests || 0}</td><td>${fmtTok(pUsage.prompt_tokens)}</td><td>${fmtTok(pUsage.output)}</td></tr>` +
    `<tr><td>Executor</td><td>${eUsage.requests || 0}</td><td>${fmtTok(eUsage.prompt_tokens)}</td><td>${fmtTok(eUsage.output)}</td></tr>` +
    `</tbody></table></div>`
  );
}

export function renderDiffTab(store) {
  const s = store.snapshot;
  const diff = s.diff;
  const hist = s.history;
  const recalls = s.historyRecalls;

  let diffSection = `<div class="dim" style="font-size:12px">No file changes in the last turn.</div>`;
  if (diff && diff.files?.length) {
    const fileBlocks = diff.files.map((f) =>
      `<div style="border:1px solid var(--border);border-radius:8px;overflow:hidden;margin-top:6px">` +
      `<div style="padding:5px 9px;background:var(--bg-elev);font-family:var(--font-mono);font-size:11.5px;display:flex;justify-content:space-between">` +
      `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(f.path)}</span>` +
      `<span><span style="color:var(--ok)">+${f.additions}</span> <span style="color:var(--danger)">-${f.deletions}</span></span>` +
      `</div>` +
      (f.diff ? `<div style="max-height:220px;overflow:auto;background:var(--bg-code)">${renderUnifiedDiff(f.diff)}</div>` : `<div class="dim" style="padding:6px 9px;font-size:11.5px">${escapeHtml(f.status)}</div>`) +
      `</div>`
    ).join("");
    diffSection =
      `<div class="row-gap" style="justify-content:space-between">` +
      `<span class="dim" style="font-size:12px">Before: ${escapeHtml(diff.label || "last turn")}</span>` +
      `<button class="btn sm danger" data-action="open-revert-modal">Revert Last Turn</button>` +
      `</div>${fileBlocks}`;
  }

  const turns = hist?.turns || [];
  const histRows = turns.length
    ? turns.map((t) => {
        if (t.is_compacted && !t.num) {
          return `<div class="msg-compact-divider">Compacted ${escapeHtml(t.when || "")}</div>`;
        }
        const picked = recalls.get(t.num);
        return (
          `<div style="border:1px solid var(--border);border-radius:8px;padding:7px 9px;background:var(--bg-elev);display:flex;flex-direction:column;gap:4px">` +
          `<div class="row-gap" style="justify-content:space-between">` +
          `<strong class="mono" style="font-size:11.5px">Turn #${t.num}${t.n_tools ? ` · ${t.n_tools} tools` : ""}</strong>` +
          `<div class="row-gap">` +
          `<button class="btn sm ${picked === "text" ? "primary" : ""}" data-recall-turn="${t.num}" data-recall-mode="text">Recall</button>` +
          (t.n_tools ? `<button class="btn sm ${picked === "full" ? "primary" : ""}" data-recall-turn="${t.num}" data-recall-mode="full">+Tools</button>` : "") +
          `</div></div>` +
          `<div style="font-size:12px;color:var(--text)">${escapeHtml(t.preview_user || "(system)")}</div>` +
          (t.preview_assistant ? `<div class="dim" style="font-size:11.5px">${escapeHtml(t.preview_assistant)}</div>` : "") +
          `</div>`
        );
      }).join("")
    : `<div class="dim" style="font-size:12px">No history yet.</div>`;

  return (
    `<div class="panel-card">` +
    `<div class="panel-title"><span>Last Turn Diff (/diff & /revert)</span><button class="btn sm" data-action="refresh-diff">Refresh</button></div>` +
    diffSection +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>History & Compaction (/history)</span><button class="btn sm" data-action="compact-now">Compact Now</button></div>` +
    `<div class="row-gap">` +
    `<input type="text" id="history-search" placeholder="Search turns…" style="flex:1;padding:5px 8px;background:var(--bg-input);border:1px solid var(--border);border-radius:6px;font-size:12px">` +
    `<button class="btn sm" data-action="history-search-go">Find</button>` +
    `</div>` +
    (recalls.size ? `<div class="row-gap"><button class="btn sm primary" data-action="history-apply-recall">Attach ${recalls.size} turn(s) to next message</button><button class="btn sm" data-action="history-drop-recall">Drop</button></div>` : "") +
    `<div style="display:flex;flex-direction:column;gap:6px;max-height:360px;overflow-y:auto">${histRows}</div>` +
    `</div>`
  );
}

export function renderTasksTab(store) {
  const s = store.snapshot.server;
  if (!s) return `<div class="muted">Loading…</div>`;
  const tasks = s.tasks || { todo: [], jobs: [], schedule: [] };
  const docs = store.snapshot.docs;
  const jobLogs = store.snapshot.jobLogs;

  const todoHtml = tasks.todo?.length
    ? tasks.todo.map((t) => {
        const icon = t.status === "completed" ? "✓" : t.status === "in_progress" ? "●" : "○";
        const col = t.status === "completed" ? "var(--ok)" : t.status === "in_progress" ? "var(--accent)" : "var(--text-3)";
        return `<div style="display:flex;gap:7px;font-size:12.5px"><span style="color:${col}">${icon}</span><span>${escapeHtml(t.content)}</span></div>`;
      }).join("")
    : `<div class="dim" style="font-size:12px">No active todo list.</div>`;

  const jobsHtml = tasks.jobs?.length
    ? tasks.jobs.map((j) => {
        const logObj = jobLogs.get(j.id);
        return (
          `<div style="border:1px solid var(--border);border-radius:8px;padding:7px 9px;background:var(--bg-elev);display:flex;flex-direction:column;gap:5px">` +
          `<div class="row-gap" style="justify-content:space-between">` +
          `<span class="mono" style="font-size:11.5px">#${j.id} · ${escapeHtml(j.state)}</span>` +
          `<div class="row-gap">` +
          `<button class="btn sm" data-job-log="${j.id}">Log</button>` +
          (j.running ? `<button class="btn sm danger" data-job-stop="${j.id}">Stop</button>` : "") +
          `</div></div>` +
          `<div class="mono dim" style="font-size:11px;word-break:break-all">$ ${escapeHtml(j.cmd)}</div>` +
          (logObj ? `<pre style="margin:0;padding:7px;background:var(--bg-code);border-radius:6px;font-size:11px;max-height:160px;overflow:auto;white-space:pre-wrap">${escapeHtml(logObj.log || "(no output)")}</pre>` : "") +
          `</div>`
        );
      }).join("")
    : `<div class="dim" style="font-size:12px">No background jobs.</div>`;

  const schedHtml = tasks.schedule?.length
    ? tasks.schedule.map((t) =>
        `<div style="display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:12px;padding:5px 0;border-bottom:1px solid var(--border)">` +
        `<div style="min-width:0"><div class="mono" style="color:var(--warn)">#${t.id} · ${escapeHtml(t.when)}</div><div class="muted" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(t.prompt)}</div></div>` +
        `<button class="btn sm danger" data-sched-stop="${t.id}">Stop</button>` +
        `</div>`
      ).join("")
    : `<div class="dim" style="font-size:12px">No scheduled prompts.</div>`;

  const docFiles = docs?.files || [];
  const docsHtml = docFiles.length
    ? `<div style="max-height:180px;overflow-y:auto;display:flex;flex-direction:column;gap:4px">` +
      docFiles.slice(0, 60).map((f) =>
        `<div style="display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:11.5px">` +
        `<span class="mono" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${escapeHtml(f.path)}">${escapeHtml(f.path)} (${f.passages})</span>` +
        `<button class="btn sm" data-doc-forget="${escapeHtml(f.path)}">×</button>` +
        `</div>`
      ).join("") + `</div>`
    : `<div class="dim" style="font-size:12px">No indexed documents.</div>`;

  const samp = s.sampling || {};
  const defs = s.defaults || {};
  const sampFields = [
    ["temperature", "Temp", "0.05"],
    ["top_p", "Top P", "0.05"],
    ["top_k", "Top K", "1"],
    ["min_p", "Min P", "0.05"],
    ["repetition_penalty", "Repeat Pen", "0.05"],
    ["presence_penalty", "Presence Pen", "0.1"],
    ["max_tokens", "Max Tokens", "256"],
    ["seed", "Seed", "1"],
  ].map(([k, lbl, step]) =>
    `<div class="field"><label>${lbl} <span class="dim">(${defs[k] ?? "auto"})</span></label>` +
    `<input type="number" step="${step}" data-sampling-key="${k}" value="${samp[k] ?? ""}" placeholder="${defs[k] ?? ""}"></div>`
  ).join("");

  return (
    `<div class="panel-card">` +
    `<div class="panel-title"><span>Todo List (/todo)</span>${tasks.todo?.length ? `<button class="btn sm" data-action="todo-clear">Clear</button>` : ""}</div>` +
    todoHtml +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>Background Jobs (/jobs)</span></div>` +
    jobsHtml +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>Scheduled Prompts (/schedule)</span></div>` +
    `<div class="row-gap">` +
    `<input type="text" id="sched-spec" placeholder="e.g. 10m Check tests / every 1h Status" style="flex:1;padding:5px 8px;background:var(--bg-input);border:1px solid var(--border);border-radius:6px;font-size:12px">` +
    `<button class="btn sm primary" data-action="sched-add">Add</button>` +
    `</div>` +
    schedHtml +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>Document Index (/index)</span><span class="dim" style="white-space:nowrap;text-transform:none;letter-spacing:0">${docs?.semantic ? "Semantic" : "BM25"}</span></div>` +
    `<div class="row-gap">` +
    `<button class="btn sm primary" data-action="doc-index-pick" ${s.indexing ? "disabled" : ""}>${s.indexing ? "Indexing…" : "+ Index Folder"}</button>` +
    `<button class="btn sm" data-action="doc-drop-pick">Drop Folder</button>` +
    `</div>` +
    docsHtml +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>Sampling (/set)</span><button class="btn sm" data-action="sampling-reset">Reset</button></div>` +
    `<div class="stat-grid">${sampFields}</div>` +
    `<button class="btn sm primary" data-action="sampling-apply">Apply Sampling</button>` +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>System Prompt (/system)</span></div>` +
    `<div class="field"><textarea id="system-prompt-input" rows="4" placeholder="Default agent / model system prompt…">${escapeHtml(s.system || "")}</textarea></div>` +
    `<button class="btn sm primary" data-action="system-save">Save System Prompt</button>` +
    `</div>`
  );
}
