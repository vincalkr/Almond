// tools/gui/web/inspector.js — Right Inspector tab renderers (Monitor, Agent, Orchestrator, Diff/History, Tasks/Docs/Settings).

import { escapeHtml, renderUnifiedDiff } from "./markdown.js";
import { renderSparkline, renderTodoListItems, todoStats } from "./components.js";
import { fmtBytes, fmtNum, fmtTok } from "./store.js";
import { getToken } from "./api.js";
import { t } from "./i18n.js";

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
    const rawErr = String(payload?.error || "");
    const noModel = !server?.model || /no model is loaded|\b503\b/i.test(rawErr);
    const msg = t(noModel ? "mon_no_model" : "mon_waiting");
    return (
      `<div class="panel-card"><div class="panel-title"><span>${escapeHtml(t("mon_title"))}</span></div>` +
      `<div class="muted" style="font-size:12px;line-height:1.45">${escapeHtml(msg)}</div></div>`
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
    liveBadge = `<span style="color:var(--warn);${normStyle}">${escapeHtml(t("mon_reading", { read: fmtNum(live.prompt_read), total: fmtNum(live.prompt_total) }))}</span>`;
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

  const GIB = 1024 ** 3;
  const gpuCards = gpus.map((g, idx) => {
    const vramUsedGb = g.mem_used != null
      ? g.mem_used / GIB
      : (g.vram_used_mib != null ? g.vram_used_mib / 1024 : (g.vram_used ? g.vram_used / GIB : 0));
    const vramTotGb = g.mem_total != null
      ? g.mem_total / GIB
      : (g.vram_total_mib != null ? g.vram_total_mib / 1024 : (g.vram_total ? g.vram_total / GIB : 1));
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
      `<div class="stat-box"><div class="stat-label">${escapeHtml(t("mon_vram"))}</div><div class="stat-val">${vramUsedGb.toFixed(1)} / ${vramTotGb.toFixed(1)} GiB</div></div>` +
      `<div class="stat-box"><div class="stat-label">${escapeHtml(t("mon_temp_power"))}</div><div class="stat-val">${temp != null ? fmtNum(temp, 0) + "°C" : "-"} · ${power != null ? fmtNum(power, 0) + "W" : "-"}${pwrLim ? `<span class="dim" style="font-size:11px">/${fmtNum(pwrLim, 0)}</span>` : ""}</div></div>` +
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
    emapHtml = `<div class="panel-card"><div class="panel-title"><span>${escapeHtml(t("mon_expert_map"))}</span></div><div class="stat-grid">${entries}</div></div>`;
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
  const hwBadge = escapeHtml(t("mon_hw_err", { n: hwErrs }));

  return (
    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("mon_engine_live"))}</span>${liveBadge}</div>` +
    `<div class="mono" style="font-size:12.5px;font-weight:600">${escapeHtml(eng.model || server?.model || "-")}</div>` +
    (state === "reading" && Number(live.prompt_total) > 0
      ? (() => {
          const pct = Math.min(100, (Number(live.prompt_read || 0) / Math.max(1, Number(live.prompt_total))) * 100);
          const pp = Number(live.prefill_tok_s_mean);
          const ppTxt = Number.isFinite(pp) && pp > 0 ? `${fmtNum(pp, 0)} tok/s` : "";
          return (
            `<div class="dim mono" style="font-size:11px;display:flex;justify-content:space-between;margin-top:4px">` +
            `<span>${pct.toFixed(0)}%</span>` +
            `<span style="color:var(--warn);font-weight:600">${escapeHtml(ppTxt)}</span>` +
            `</div>` +
            `<div class="progress-bar" style="margin:3px 0 6px"><div style="width:${pct.toFixed(1)}%;background:var(--warn)"></div></div>`
          );
        })()
      : "") +
    renderSparkline(hist.tok_s, "var(--accent)") +
    (() => {
      const parallel = Number(live.parallel || eng.batch_slots || 0);
      const totalSlots = parallel > 0 ? parallel : 1;
      const activeSlots = parallel > 0
        ? Number(live.running || 0)
        : (state === "reading" || state === "generating" ? 1 : 0);
      const queued = Number(live.queued || live.waiting || 0);
      const slotTxt = `${activeSlots}/${totalSlots}${queued > 0 ? ` +${queued}` : ""}`;
      return (
        `<div class="stat-grid cols-3">` +
        `<div class="stat-box"><div class="stat-label">${escapeHtml(t("mon_expert_cache"))}</div><div class="stat-val">${eng.expert_slots != null ? fmtNum(eng.expert_slots) : "-"}</div></div>` +
        `<div class="stat-box"><div class="stat-label">${escapeHtml(t("mon_conv_cache"))}</div><div class="stat-val">${cc.requests ? `${cc.requests_reused}/${cc.requests}` : "-"}</div></div>` +
        `<div class="stat-box"><div class="stat-label">${escapeHtml(t("mon_slots"))}</div><div class="stat-val">${escapeHtml(slotTxt)}</div></div>` +
        `</div>`
      );
    })() +
    `<div class="row-gap">` +
    `<button class="btn sm" data-action="forget-cache">${escapeHtml(t("mon_clear_kv"))}</button>` +
    (server?.routed ? `<button class="btn sm" data-action="open-free-gpu">${escapeHtml(t("mon_free_gpu"))}</button>` : "") +
    `</div>` +
    `</div>` +
    gpuCards +
    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("mon_host_sys"))}</span><span class="mono" style="${normStyle}">${hwErrs ? `<span style="color:var(--danger)">${hwBadge}</span>` : hwBadge}</span></div>` +
    `<div class="stat-grid">` +
    `<div class="stat-box"><div class="stat-label">${escapeHtml(t("mon_cpu"))}</div><div class="stat-val">${cpuPct != null ? fmtNum(cpuPct, 1) + "%" : "-"}</div></div>` +
    `<div class="stat-box"><div class="stat-label">${escapeHtml(t("mon_ram"))}</div><div class="stat-val">${ramUsed != null ? `${(ramUsed / GIB).toFixed(1)}/${(ramTotal / GIB).toFixed(0)} GiB` : "-"}</div></div>` +
    `</div>` +
    ((diskRead != null || ptMode) ? `<div class="dim mono" style="font-size:11px;display:flex;justify-content:space-between"><span>${diskRead != null ? escapeHtml(t("mon_disk_rw", { r: fmtNum(diskRead, 0), w: fmtNum(diskWrite ?? 0, 0) })) : ""}</span><span>${ptMode ? escapeHtml(t("mon_power_mode", { mode: ptMode })) : ""}</span></div>` : "") +
    `</div>` +
    emapHtml +
    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("mon_tokens_title"))}</span></div>` +
    `<table class="kv-table"><thead><tr><th>${escapeHtml(t("mon_col_scope"))}</th><th>${escapeHtml(t("mon_col_prompt"))}</th><th>${escapeHtml(t("mon_col_hit"))}</th><th>${escapeHtml(t("mon_col_out"))}</th><th>tok/s</th></tr></thead><tbody>${tokRows}</tbody></table>` +
    `</div>` +
    (reqRows ? `<div class="panel-card"><div class="panel-title"><span>${escapeHtml(t("mon_recent_req"))}</span></div><table class="kv-table"><thead><tr><th>${escapeHtml(t("mon_col_prompt"))}</th><th>${escapeHtml(t("mon_col_out"))}</th><th>pp/s</th><th>tg/s</th></tr></thead><tbody>${reqRows}</tbody></table></div>` : "")
  );
}

export function renderAgentTab(store) {
  const s = store.snapshot.server;
  if (!s) return `<div class="muted">${escapeHtml(t("loading"))}</div>`;
  const enabledTools = new Set(s.extra_tools || []);
  const toolChecks = (s.extra_tools_available || []).map((tn) =>
    `<label class="check-item"><input type="checkbox" data-extra-tool="${escapeHtml(tn)}" ${enabledTools.has(tn) ? "checked" : ""}>${escapeHtml(tn)}</label>`
  ).join("");
  const dirsHtml = (s.allowed_dirs || []).length
    ? s.allowed_dirs.map((d) => `<div class="mono" style="font-size:11.5px;color:var(--text-2);word-break:break-all">• ${escapeHtml(d)}</div>`).join("")
    : `<div class="dim" style="font-size:12px">${escapeHtml(t("ag_outside_none"))}</div>`;

  return (
    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("ag_controls"))}</span></div>` +
    toggleRow(t("ag_mode"), t("ag_mode_sub"), s.agent, `data-setting-toggle="agent"`) +
    toggleRow(t("ag_auto"), t("ag_auto_sub"), s.auto_approve, `data-setting-toggle="auto_approve"`) +
    toggleRow(t("ag_plan"), t("ag_plan_sub"), s.plan, `data-setting-toggle="plan"`) +
    toggleRow(t("ag_long"), t("ag_long_sub"), s.long_task, `data-setting-toggle="long_task"`) +
    toggleRow(t("ag_web"), t("ag_web_sub"), s.web, `data-setting-toggle="web"`) +
    toggleRow(t("ag_think"), t("ag_think_sub"), s.show_thinking, `data-setting-toggle="show_thinking"`) +
    `<div class="toggle-row">` +
    `<div><div>${escapeHtml(t("ag_think_lines"))}</div><small>${escapeHtml(t("ag_think_lines_sub"))}</small></div>` +
    `<input class="think-lines-input" type="number" min="0" max="100" step="1" data-setting-number="think_lines" value="${escapeHtml(String(s.think_lines ?? 12))}">` +
    `</div>` +
    toggleRow(t("ag_verbose"), t("ag_verbose_sub"), s.verbose, `data-setting-toggle="verbose"`) +
    toggleRow(t("ag_voice"), t("ag_voice_sub"), s.voice, `data-setting-toggle="voice"`) +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("ag_gui_title"))}</span></div>` +
    toggleRow(t("ag_gui_label"), s.model_info?.images ? t("ag_gui_vision_ok") : t("ag_gui_vision_no"), s.gui_use, `data-setting-toggle="gui_use"`) +
    (s.gui_agent_status ? `<div class="dim" style="font-size:11.5px">${escapeHtml(s.gui_agent_status)}</div>` : "") +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("ag_tools_title"))}</span>` +
    `<div class="row-gap"><button class="btn sm" data-action="tools-all">${escapeHtml(t("btn_all"))}</button><button class="btn sm" data-action="tools-none">${escapeHtml(t("btn_none"))}</button></div>` +
    `</div>` +
    `<div class="check-grid">${toolChecks}</div>` +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("ag_goal_title"))}</span></div>` +
    `<div class="field"><label>${escapeHtml(t("ag_goal_label"))}</label>` +
    `<input type="text" id="goal-input" value="${escapeHtml(s.goal || "")}" placeholder="${escapeHtml(t("ag_goal_ph"))}"></div>` +
    `<div class="row-gap">` +
    `<button class="btn sm primary" data-action="set-goal">${escapeHtml(t("ag_goal_set"))}</button>` +
    (s.goal ? `<button class="btn sm danger" data-action="clear-goal">${escapeHtml(t("ag_goal_clear"))}</button>` : "") +
    `</div></div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("ag_outside_title"))}</span></div>` +
    toggleRow(t("ag_allow_tmp"), t("ag_allow_tmp_sub"), s.allow_tmp, `data-setting-toggle="allow_tmp"`) +
    dirsHtml +
    `<div class="row-gap">` +
    `<button class="btn sm" data-action="allow-dir-pick">${escapeHtml(t("ag_allow_folder"))}</button>` +
    `<button class="btn sm" data-action="clear-allowed-dirs">${escapeHtml(t("ag_goal_clear"))}</button>` +
    `</div></div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("ag_mcp_title"))}</span></div>` +
    `<div class="dim" style="font-size:12px">${s.mcp_names?.length ? escapeHtml(s.mcp_names.join(", ")) : escapeHtml(t("ag_mcp_none"))}</div>` +
    `<button class="btn sm" data-action="load-mcp-pick">${escapeHtml(t("ag_mcp_load"))}</button>` +
    `</div>`
  );
}

export function renderOrchTab(store) {
  const s = store.snapshot.server;
  if (!s) return `<div class="muted">${escapeHtml(t("loading"))}</div>`;
  const o = s.orch || {};
  const modelOpts = (cur) => {
    const list = s.models || [];
    return `<option value="">${escapeHtml(t("orch_select_ph"))}</option>` + list.map((m) =>
      `<option value="${escapeHtml(m.id)}" ${m.id === cur ? "selected" : ""}>${escapeHtml(m.id)}</option>`
    ).join("");
  };
  const levelsFor = (mid, cur) => {
    const found = (s.models || []).find((m) => m.id === mid);
    const lvls = found?.reasoning_levels || ["off", "low", "medium", "high", "max", "xhigh"];
    return `<option value="default" ${!cur ? "selected" : ""}>${escapeHtml(t("orch_default_lvl"))}</option>` +
      lvls.map((l) => `<option value="${escapeHtml(l)}" ${l === cur ? "selected" : ""}>${escapeHtml(l)}</option>`).join("");
  };

  const pUsage = o.usage_by_role?.planner || {};
  const eUsage = o.usage_by_role?.executor || {};

  return (
    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("orch_title"))}</span>` +
    (o.phase ? `<span class="msg-phase-tag">${escapeHtml(o.phase)}</span>` : "") +
    `</div>` +
    (!s.routed ? `<div style="color:var(--warn);font-size:12px">${escapeHtml(t("orch_single_warn"))}</div>` : "") +
    toggleRow(t("orch_enable"), t("orch_enable_sub"), o.enabled, `data-orch-toggle="enabled"`) +
    `<div class="field"><label>${escapeHtml(t("orch_planner"))}</label><select data-orch-field="planner">${modelOpts(o.planner)}</select></div>` +
    `<div class="field"><label>${escapeHtml(t("orch_planner_think"))}</label><select data-orch-field="planner_think">${levelsFor(o.planner, o.planner_think)}</select></div>` +
    `<div class="field"><label>${escapeHtml(t("orch_executor"))}</label><select data-orch-field="executor">${modelOpts(o.executor)}</select></div>` +
    `<div class="field"><label>${escapeHtml(t("orch_executor_think"))}</label><select data-orch-field="executor_think">${levelsFor(o.executor, o.executor_think)}</select></div>` +
    toggleRow(t("orch_auto"), t("orch_auto_sub"), o.auto, `data-orch-toggle="auto"`) +
    `<div class="stat-grid">` +
    `<div class="field"><label>${escapeHtml(t("orch_review"))}</label><select data-orch-field="review">` +
    ["ask", "always", "never"].map((r) => `<option value="${r}" ${o.review === r ? "selected" : ""}>${r}</option>`).join("") +
    `</select></div>` +
    `<div class="field"><label>${escapeHtml(t("orch_max_rounds"))}</label><input type="number" min="1" max="10" value="${o.max_rounds || 3}" data-orch-field="max_rounds"></div>` +
    `</div>` +
    `<button class="btn primary" data-action="orch-save">${escapeHtml(t("orch_save"))}</button>` +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("orch_usage_title"))}</span></div>` +
    `<table class="kv-table"><thead><tr><th>${escapeHtml(t("orch_col_role"))}</th><th>${escapeHtml(t("orch_col_req"))}</th><th>${escapeHtml(t("mon_col_prompt"))}</th><th>${escapeHtml(t("mon_col_out"))}</th></tr></thead><tbody>` +
    `<tr><td>${escapeHtml(t("orch_role_planner"))}</td><td>${pUsage.requests || 0}</td><td>${fmtTok(pUsage.prompt_tokens)}</td><td>${fmtTok(pUsage.output)}</td></tr>` +
    `<tr><td>${escapeHtml(t("orch_role_executor"))}</td><td>${eUsage.requests || 0}</td><td>${fmtTok(eUsage.prompt_tokens)}</td><td>${fmtTok(eUsage.output)}</td></tr>` +
    `</tbody></table></div>`
  );
}

export function renderDiffTab(store) {
  const s = store.snapshot;
  const diff = s.diff;
  const hist = s.history;
  const recalls = s.historyRecalls;

  let diffSection = `<div class="dim" style="font-size:12px">${escapeHtml(t("diff_none"))}</div>`;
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
      `<span class="dim" style="font-size:12px">${escapeHtml(t("diff_before", { label: diff.label || t("diff_last_turn") }))}</span>` +
      `<button class="btn sm danger" data-action="open-revert-modal">${escapeHtml(t("diff_revert_btn"))}</button>` +
      `</div>${fileBlocks}`;
  }

  const turns = hist?.turns || [];
  const histRows = turns.length
    ? turns.map((tn) => {
        if (tn.is_compacted && !tn.num) {
          return `<div class="msg-compact-divider">${escapeHtml(t("compacted_conv", { when: tn.when || "" }).trim())}</div>`;
        }
        const picked = recalls.get(tn.num);
        return (
          `<div style="border:1px solid var(--border);border-radius:8px;padding:7px 9px;background:var(--bg-elev);display:flex;flex-direction:column;gap:4px">` +
          `<div class="row-gap" style="justify-content:space-between">` +
          `<strong class="mono" style="font-size:11.5px">${escapeHtml(t("hist_turn", { n: tn.num }))}${tn.n_tools ? ` · ${escapeHtml(t("hist_tools_n", { n: tn.n_tools }))}` : ""}</strong>` +
          `<div class="row-gap">` +
          `<button class="btn sm ${picked === "text" ? "primary" : ""}" data-recall-turn="${tn.num}" data-recall-mode="text">${escapeHtml(t("hist_recall"))}</button>` +
          (tn.n_tools ? `<button class="btn sm ${picked === "full" ? "primary" : ""}" data-recall-turn="${tn.num}" data-recall-mode="full">${escapeHtml(t("hist_recall_tools"))}</button>` : "") +
          `</div></div>` +
          `<div style="font-size:12px;color:var(--text)">${escapeHtml(tn.preview_user || "(system)")}</div>` +
          (tn.preview_assistant ? `<div class="dim" style="font-size:11.5px">${escapeHtml(tn.preview_assistant)}</div>` : "") +
          `</div>`
        );
      }).join("")
    : `<div class="dim" style="font-size:12px">${escapeHtml(t("hist_none"))}</div>`;

  return (
    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("diff_title"))}</span><button class="btn sm" data-action="refresh-diff">${escapeHtml(t("diff_refresh"))}</button></div>` +
    diffSection +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("hist_title"))}</span><button class="btn sm" data-action="compact-now">${escapeHtml(t("hist_compact"))}</button></div>` +
    `<div class="row-gap">` +
    `<input type="text" id="history-search" placeholder="${escapeHtml(t("hist_search_ph"))}" style="flex:1;padding:5px 8px;background:var(--bg-input);border:1px solid var(--border);border-radius:6px;font-size:12px">` +
    `<button class="btn sm" data-action="history-search-go">${escapeHtml(t("hist_find"))}</button>` +
    `</div>` +
    (recalls.size ? `<div class="row-gap"><button class="btn sm primary" data-action="history-apply-recall">${escapeHtml(t("hist_attach_n", { n: recalls.size }))}</button><button class="btn sm" data-action="history-drop-recall">${escapeHtml(t("hist_drop"))}</button></div>` : "") +
    `<div style="display:flex;flex-direction:column;gap:6px;max-height:360px;overflow-y:auto">${histRows}</div>` +
    `</div>`
  );
}

export function renderTasksTab(store) {
  const s = store.snapshot.server;
  if (!s) return `<div class="muted">${escapeHtml(t("loading"))}</div>`;
  const tasks = s.tasks || { todo: [], jobs: [], schedule: [] };
  const docs = store.snapshot.docs;
  const jobLogs = store.snapshot.jobLogs;

  const todoSt = todoStats(tasks.todo);
  const todoHtml = todoSt.total
    ? `<div class="todo-bar" aria-hidden="true"><div class="todo-bar-fill ${todoSt.allDone ? "done" : ""}" style="width:${todoSt.pct}%"></div></div>` +
      renderTodoListItems(tasks.todo)
    : `<div class="dim" style="font-size:12px">${escapeHtml(t("tasks_todo_none"))}</div>`;

  const jobsHtml = tasks.jobs?.length
    ? tasks.jobs.map((j) => {
        const logObj = jobLogs.get(j.id);
        return (
          `<div style="border:1px solid var(--border);border-radius:8px;padding:7px 9px;background:var(--bg-elev);display:flex;flex-direction:column;gap:5px">` +
          `<div class="row-gap" style="justify-content:space-between">` +
          `<span class="mono" style="font-size:11.5px">#${j.id} · ${escapeHtml(j.state)}</span>` +
          `<div class="row-gap">` +
          `<button class="btn sm" data-job-log="${j.id}">${escapeHtml(t("tasks_job_log"))}</button>` +
          (j.running ? `<button class="btn sm danger" data-job-stop="${j.id}">${escapeHtml(t("btn_stop"))}</button>` : "") +
          `</div></div>` +
          `<div class="mono dim" style="font-size:11px;word-break:break-all">$ ${escapeHtml(j.cmd)}</div>` +
          (logObj ? `<pre style="margin:0;padding:7px;background:var(--bg-code);border-radius:6px;font-size:11px;max-height:160px;overflow:auto;white-space:pre-wrap">${escapeHtml(logObj.log || t("tasks_no_output"))}</pre>` : "") +
          `</div>`
        );
      }).join("")
    : `<div class="dim" style="font-size:12px">${escapeHtml(t("tasks_jobs_none"))}</div>`;

  const schedHtml = tasks.schedule?.length
    ? tasks.schedule.map((it) =>
        `<div style="display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:12px;padding:5px 0;border-bottom:1px solid var(--border)">` +
        `<div style="min-width:0"><div class="mono" style="color:var(--warn)">#${it.id} · ${escapeHtml(it.when)}</div><div class="muted" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(it.prompt)}</div></div>` +
        `<button class="btn sm danger" data-sched-stop="${it.id}">${escapeHtml(t("btn_stop"))}</button>` +
        `</div>`
      ).join("")
    : `<div class="dim" style="font-size:12px">${escapeHtml(t("tasks_sched_none"))}</div>`;

  const docFiles = docs?.files || [];
  const docsHtml = docFiles.length
    ? `<div style="max-height:180px;overflow-y:auto;display:flex;flex-direction:column;gap:4px">` +
      docFiles.slice(0, 60).map((f) =>
        `<div style="display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:11.5px">` +
        `<span class="mono" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${escapeHtml(f.path)}">${escapeHtml(f.path)} (${f.passages})</span>` +
        `<button class="btn sm" data-doc-forget="${escapeHtml(f.path)}">×</button>` +
        `</div>`
      ).join("") + `</div>`
    : `<div class="dim" style="font-size:12px">${escapeHtml(t("tasks_docs_none"))}</div>`;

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
    `<div class="panel-title"><span class="row-gap" style="gap:6px">${escapeHtml(t("tasks_todo_title"))}${todoSt.total ? `<span class="todo-pill ${todoSt.allDone ? "done" : todoSt.active ? "active" : ""}">${todoSt.done}/${todoSt.total}</span>` : ""}</span>${todoSt.total ? `<button class="btn sm" data-action="todo-clear">${escapeHtml(t("ag_goal_clear"))}</button>` : ""}</div>` +
    todoHtml +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("tasks_jobs_title"))}</span></div>` +
    jobsHtml +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("tasks_sched_title"))}</span></div>` +
    `<div class="row-gap">` +
    `<input type="text" id="sched-spec" placeholder="${escapeHtml(t("tasks_sched_ph"))}" style="flex:1;padding:5px 8px;background:var(--bg-input);border:1px solid var(--border);border-radius:6px;font-size:12px">` +
    `<button class="btn sm primary" data-action="sched-add">${escapeHtml(t("tasks_sched_add"))}</button>` +
    `</div>` +
    schedHtml +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("tasks_docs_title"))}</span><span class="dim" style="white-space:nowrap;text-transform:none;letter-spacing:0">${escapeHtml(docs?.semantic ? t("tasks_docs_semantic") : t("tasks_docs_bm25"))}</span></div>` +
    `<div class="row-gap">` +
    `<button class="btn sm primary" data-action="doc-index-pick" ${s.indexing ? "disabled" : ""}>${escapeHtml(s.indexing ? t("tasks_docs_indexing") : t("tasks_docs_index_btn"))}</button>` +
    `<button class="btn sm" data-action="doc-drop-pick">${escapeHtml(t("tasks_docs_drop_btn"))}</button>` +
    `</div>` +
    docsHtml +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("tasks_samp_title"))}</span><button class="btn sm" data-action="sampling-reset">${escapeHtml(t("tasks_samp_reset"))}</button></div>` +
    `<div class="stat-grid">${sampFields}</div>` +
    `<button class="btn sm primary" data-action="sampling-apply">${escapeHtml(t("tasks_samp_apply"))}</button>` +
    `</div>` +

    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("tasks_sys_title"))}</span></div>` +
    `<div class="field"><textarea id="system-prompt-input" rows="4" placeholder="${escapeHtml(t("tasks_sys_ph"))}">${escapeHtml(s.system || "")}</textarea></div>` +
    `<button class="btn sm primary" data-action="system-save">${escapeHtml(t("tasks_sys_save"))}</button>` +
    `</div>`
  );
}

export function renderGitTab(store) {
  const s = store.snapshot;
  const g = s.git;
  const diffs = s.gitDiffs || new Map();

  if (!g) {
    return `<div class="panel-card"><div class="panel-title"><span>${escapeHtml(t("git_title"))}</span></div><div class="dim">${escapeHtml(t("loading"))}</div></div>`;
  }
  if (!g.is_repo) {
    return (
      `<div class="panel-card">` +
      `<div class="panel-title"><span>${escapeHtml(t("git_title"))}</span><button class="btn sm" data-action="git-refresh">${escapeHtml(t("art_refresh"))}</button></div>` +
      `<div class="dim" style="font-size:12px">${escapeHtml(t("git_not_repo"))}</div>` +
      `</div>`
    );
  }

  const ab = (g.ahead || g.behind)
    ? `<span class="dim mono" style="font-size:11px">${escapeHtml(t("git_ahead_behind", { ahead: g.ahead || 0, behind: g.behind || 0 }))}</span>`
    : "";

  const renderGroup = (title, items, scope) => {
    if (!items?.length) return "";
    const rows = items.map((it) => {
      const key = `${scope}:${it.path}`;
      const diffData = diffs.get(key);
      const stCls = it.status === "?" ? "st-Q" : `st-${it.status}`;
      const stats = (it.additions != null || it.deletions != null)
        ? `<span class="mono" style="font-size:10.5px;flex-shrink:0"><span style="color:var(--ok)">+${it.additions ?? 0}</span> <span style="color:var(--danger)">-${it.deletions ?? 0}</span></span>`
        : "";
      const prevBtn = it.previewable && it.abs_path
        ? `<button class="tool-preview-btn" type="button" style="margin:0" data-preview-path="${escapeHtml(it.abs_path)}" title="${escapeHtml(t("git_preview"))}">👁</button>`
        : "";
      let inlineDiff = "";
      if (diffData) {
        if (diffData.binary) {
          inlineDiff = `<div class="git-diff-inline dim" style="padding:7px 9px;font-size:11.5px">${escapeHtml(t("git_binary"))}</div>`;
        } else if (diffData.diff) {
          inlineDiff = `<div class="git-diff-inline">${renderUnifiedDiff(diffData.diff)}</div>`;
        }
      }
      return (
        `<div class="git-file-block">` +
        `<div class="git-file-row" data-git-diff-path="${escapeHtml(it.path)}" data-git-diff-scope="${scope}">` +
        `<span class="git-badge ${stCls}">${escapeHtml(it.status)}</span>` +
        `<span class="git-file-path" title="${escapeHtml(it.path)}">${escapeHtml(it.path)}</span>` +
        `${stats}${prevBtn}` +
        `</div>${inlineDiff}</div>`
      );
    }).join("");
    return `<div class="git-section-label">${escapeHtml(title)} (${items.length})</div>${rows}`;
  };

  const anyChanges = (g.staged?.length || 0) + (g.unstaged?.length || 0) + (g.untracked?.length || 0) > 0;
  const body = anyChanges
    ? renderGroup(t("git_staged"), g.staged, "staged") +
      renderGroup(t("git_unstaged"), g.unstaged, "unstaged") +
      renderGroup(t("git_untracked"), g.untracked, "untracked")
    : `<div class="dim" style="font-size:12px">${escapeHtml(t("git_clean"))}</div>`;

  const commits = (g.recent_commits || []).map((c) =>
    `<div class="git-commit-row"><span class="git-commit-hash">${escapeHtml(c.hash)}</span><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(c.subject)}</span></div>`
  ).join("");

  return (
    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("git_title"))}</span><button class="btn sm" data-action="git-refresh">${escapeHtml(t("art_refresh"))}</button></div>` +
    `<div class="git-branch-row"><span>⎇ ${escapeHtml(g.branch || "HEAD")}</span>${ab}</div>` +
    body +
    `</div>` +
    (commits
      ? `<div class="panel-card"><div class="panel-title"><span>${escapeHtml(t("git_recent"))}</span></div>${commits}</div>`
      : "")
  );
}

export function renderArtifactsTab(store) {
  const s = store.snapshot;
  const data = s.artifacts;
  const filter = s.artifactFilter || "all";
  const search = (s.artifactSearch || "").trim().toLowerCase();
  const tok = encodeURIComponent(getToken());

  const chips = [
    ["all", t("art_filter_all")],
    ["html", t("art_filter_html")],
    ["images", t("art_filter_images")],
    ["docs", t("art_filter_docs")],
  ].map(([k, lbl]) =>
    `<button type="button" class="art-chip ${filter === k ? "active" : ""}" data-art-filter="${k}">${escapeHtml(lbl)}</button>`
  ).join("");

  const items = (data?.items || []).filter((it) => {
    if (filter === "html" && it.kind !== "html") return false;
    if (filter === "images" && it.kind !== "image" && it.kind !== "svg") return false;
    if (filter === "docs" && !["markdown", "pdf", "code", "text"].includes(it.kind)) return false;
    if (search && !it.name.toLowerCase().includes(search) && !it.rel.toLowerCase().includes(search)) return false;
    return true;
  });

  const rows = items.length
    ? `<div class="art-list">` + items.map((it) => {
        const isImg = it.kind === "image" || it.kind === "svg";
        const thumb = isImg
          ? `<div class="art-thumb"><img loading="lazy" alt="" src="/api/artifact/raw?path=${encodeURIComponent(it.path)}&token=${tok}"></div>`
          : `<div class="art-thumb"><span class="art-kind-badge k-${it.kind}">${escapeHtml((it.ext || it.kind).replace(".", "").toUpperCase().slice(0, 4))}</span></div>`;
        const refLabel = it.source_chat ? `${t("art_ref_badge")} · ${it.source_chat}` : t("art_ref_badge");
        const refBadge = it.is_ref
          ? `<span class="ref-art-src" title="${escapeHtml(it.source_chat ? `${t("art_ref_badge")} · ${it.source_chat}` : t("art_ref_badge"))}">${escapeHtml(refLabel)}</span>`
          : "";
        const delBtn = (it.is_ref && !it.in_cwd)
          ? ""
          : `<button type="button" class="art-del-btn" data-art-del="${escapeHtml(it.path)}" data-art-name="${escapeHtml(it.name)}" title="${escapeHtml(t("art_delete"))}" aria-label="${escapeHtml(t("art_delete"))}">` +
            `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg>` +
            `</button>`;
        return (
          `<div class="art-item-row">` +
          `<button type="button" class="art-item" data-preview-path="${escapeHtml(it.path)}" title="${escapeHtml(it.path)}">` +
          `${thumb}` +
          `<div class="art-meta">` +
          `<div class="row-gap" style="gap:5px"><span class="art-name">${escapeHtml(it.name)}</span>${refBadge}</div>` +
          `<div class="art-sub">${escapeHtml(it.rel)} · ${fmtBytes(it.size)}</div>` +
          `</div></button>` +
          `<button type="button" class="art-ref-btn" data-art-attach="${escapeHtml(it.path)}" data-art-name="${escapeHtml(it.name)}" data-art-kind="${escapeHtml(it.kind)}" data-art-size="${it.size}" title="${escapeHtml(t("art_attach"))}" aria-label="${escapeHtml(t("art_attach"))}">` +
          `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg>` +
          `</button>` +
          `${delBtn}</div>`
        );
      }).join("") + `</div>`
    : `<div class="dim" style="font-size:12px">${escapeHtml(t("art_none"))}</div>`;

  return (
    `<div class="panel-card">` +
    `<div class="panel-title"><span>${escapeHtml(t("art_title"))}</span>` +
    `<button type="button" class="icon-btn art-refresh-btn" data-action="art-refresh" title="${escapeHtml(t("art_refresh"))}" aria-label="${escapeHtml(t("art_refresh"))}">` +
    `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>` +
    `</button></div>` +
    `<div class="art-actions-row">` +
    `<button type="button" class="btn sm" data-action="art-from-chats">${escapeHtml(t("art_from_chats"))}</button>` +
    `<button type="button" class="btn sm" data-action="art-pick-file">${escapeHtml(t("art_open_file"))}</button>` +
    `</div>` +
    `<div class="field"><input type="text" id="art-search" value="${escapeHtml(s.artifactSearch || "")}" placeholder="${escapeHtml(t("art_search_ph"))}"></div>` +
    `<div class="art-filters">${chips}</div>` +
    `${rows}` +
    `</div>`
  );
}
