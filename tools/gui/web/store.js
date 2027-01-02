// tools/gui/web/store.js — Reactive client state store (ES2022 EventTarget with private #state).

import { getLang, t } from "./i18n.js";

export class AppStore extends EventTarget {
  #state = {
    conn: "connecting",
    server: null,          // snapshot from /api/state
    messages: [],          // normalized messages from /api/messages
    archived: null,        // read-only pre-compaction messages from /api/chat/archived
    archivedExpanded: true,
    archivedLoading: false,
    sessions: [],          // list from /api/sessions
    notices: [],           // transient system say() notices
    loadProgress: null,    // { model, phase, elapsed, done, error } | null
    stream: null,          // active streaming assistant draft
    liveTools: [],         // live tool executions during active turn
    pendingGates: [],      // active interactive gates from server
    attachments: [],       // composer attachments [{ kind: "image"|"file", name, dataUrl?, text?, chars? }]
    inspectorTab: "monitor",
    sidebarOpen: true,
    inspectorOpen: false,
    theme: localStorage.getItem("almond_theme") || document.documentElement.dataset.theme || "dark",
    metrics: null,
    metricsHistory: {
      tok_s: [],
      gpu0: [],
      gpu1: [],
      cpu: [],
    },
    diff: null,
    git: null,
    gitDiffs: new Map(),       // "${scope}:${path}" -> { path, scope, binary, diff }
    artifacts: null,
    artifactFilter: "all",
    artifactSearch: "",
    viewer: null,              // active artifact viewer modal state
    history: null,
    historyRecalls: new Map(), // num -> "text" | "full"
    docs: null,
    jobLogs: new Map(),        // jobId -> { cmd, state, log }
    paletteOpen: false,
    autoScroll: true,
    todoDockExpanded: false,
    todoDockDismissedSig: "",
  };

  get snapshot() {
    return this.#state;
  }

  get(key) {
    return this.#state[key];
  }

  set(patch, topic = "change") {
    Object.assign(this.#state, patch);
    this.dispatchEvent(new CustomEvent(topic, { detail: patch }));
    if (topic !== "change") {
      this.dispatchEvent(new CustomEvent("change", { detail: patch }));
    }
  }

  on(topic, fn) {
    this.addEventListener(topic, (e) => fn(e.detail, this.#state));
  }

  pushMetricSample(m) {
    const h = this.#state.metricsHistory;
    const cap = 60;
    const push = (arr, v) => {
      arr.push(Number.isFinite(v) ? v : 0);
      if (arr.length > cap) arr.shift();
    };
    const live = m?.live ?? {};
    const hw = m?.hardware ?? {};
    const gpus = hw.gpus ?? m?.gpus ?? [];
    const sys = m?.system ?? {};
    push(h.tok_s, Number(live.tok_s ?? hw.tok_s ?? 0));
    push(h.gpu0, Number(gpus[0]?.util ?? gpus[0]?.busy_pct ?? gpus[0]?.util_pct ?? hw.gpu_util ?? 0));
    push(h.gpu1, Number(gpus[1]?.util ?? gpus[1]?.busy_pct ?? gpus[1]?.util_pct ?? 0));
    push(h.cpu, Number(hw.cpu ?? sys.cpu_pct ?? 0));
  }

  resetTurnStreams() {
    this.set({ stream: null, liveTools: [] }, "stream");
  }
}

export function fmtNum(n, dec = 0) {
  if (n == null || Number.isNaN(Number(n))) return "-";
  return Number(n).toLocaleString("en-US", {
    minimumFractionDigits: dec,
    maximumFractionDigits: dec,
  });
}

export function fmtTok(n) {
  if (n == null) return "0";
  const v = Number(n);
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M`;
  if (v >= 1_000) return `${(v / 1_000).toFixed(1)}K`;
  return String(Math.round(v));
}

export function fmtBytes(b) {
  if (b == null) return "-";
  const v = Number(b);
  if (v >= 1e9) return `${(v / 1e9).toFixed(1)} GB`;
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)} MB`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(0)} KB`;
  return `${v.toFixed(0)} B`;
}

export function fmtRelTime(epochSec) {
  if (!epochSec) return "";
  const d = new Date(epochSec * 1000);
  const diff = (Date.now() - d.getTime()) / 1000;
  if (diff < 60) return t("just_now");
  if (diff < 3600) return t("mins_ago", { n: Math.floor(diff / 60) });
  if (diff < 86400) return t("hours_ago", { n: Math.floor(diff / 3600) });
  return d.toLocaleDateString(getLang(), { month: "short", day: "numeric" });
}
