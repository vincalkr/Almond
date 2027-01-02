// tools/gui/web/app.js — Modern ES2022 Almond Desktop GUI controller.

import { api, connectSSE, getToken } from "./api.js";
import { AppStore, fmtBytes, fmtNum, fmtRelTime, fmtTok } from "./store.js";
import { escapeHtml, renderMarkdown } from "./markdown.js";
import { SUPPORTED_LANGS, applyI18n, getLang, setLang, t } from "./i18n.js";
import { formatStreamPhase, renderArchivedSection, renderBusyBanner, renderGateCard, renderMessageList, renderStreamingDraft, renderTodoListItems, renderToolCard, todoStats } from "./components.js";
import {
  renderAgentTab,
  renderArtifactsTab,
  renderDiffTab,
  renderGitTab,
  renderMonitorTab,
  renderOrchTab,
  renderTasksTab,
} from "./inspector.js";
import { ManagersUI } from "./managers.js";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

class AlmondApp {
  #store = new AppStore();
  #rafPending = false;
  #metricsTimer = null;
  #slashActive = 0;
  #slashMatches = [];
  #menuMode = ""; // "" | "slash" | "mention"
  #mentionMatches = [];
  #mentionRange = null;
  #mentionTimer = null;
  #mentionSeq = 0;
  #paletteActive = 0;
  #paletteMatches = [];
  #audioEl = null;
  #mediaRec = null;
  #recChunks = [];
  #disconnectSSE = null;
  #pendingMismatchAction = null;
  #lastStreamReasoning = "";
  #lastStreamContent = "";
  #lastStreamToolsSig = "";
  #lastMsgOptsSig = "";
  #lastGatesSig = "";
  #lastShowThinking = null;
  #lastThinkLines = null;
  #archivedSeq = 0;
  #lastArchivedFetchSig = "";
  #pendingUnlock = null;
  #lockModalTarget = null;
  #activeDraftKey = null;
  #justSentNew = false;
  #srvClearKey = false;
  #srvAutoStart = true;
  #srvMode = "repo";
  #managers = null;
  #lastPasteAt = 0;
  #clipBusy = false;
  #term = null;
  #termFit = null;
  #termId = null;
  #termOpen = false;
  #termResizeObs = null;
  #termResizeTimer = null;
  #termInputQueue = [];
  #termSending = false;
  #refArtifacts = [];

  constructor() {
    this.#applyTheme(this.#store.get("theme"), false);
    this.#initFontSize();
    this.#initSidebarWidth();
    this.#initInspectorWidth();
    this.#applyLang(getLang(), false, false);
    this.#managers = new ManagersUI({ toast: (m, k) => this.#toast(m, k) });
    this.#bindElements();
    this.#bindStoreListeners();
    this.#connect();
    this.#bootstrap();
  }

  #savePrefs(patch) {
    api.post("/api/ui-prefs", patch).catch(() => {});
  }

  #applyUiPrefs(prefs) {
    if (!prefs || typeof prefs !== "object") return;
    if (prefs.theme && AlmondApp.#THEMES.some((x) => x.id === prefs.theme)) {
      this.#applyTheme(prefs.theme, false);
    }
    if (Number.isFinite(prefs.font_size)) {
      this.#applyFontSize(prefs.font_size, false);
    }
    if (prefs.lang && SUPPORTED_LANGS.some((l) => l.code === prefs.lang)) {
      this.#applyLang(prefs.lang, false, false);
    }
    if (Number.isFinite(prefs.sidebar_w) && prefs.sidebar_w > 0) {
      document.documentElement.style.setProperty("--sidebar-w", `${this.#clampSidebarWidth(prefs.sidebar_w)}px`);
      try { localStorage.setItem("almond_sidebar_w", String(prefs.sidebar_w)); } catch {}
    }
    if (Number.isFinite(prefs.inspector_w) && prefs.inspector_w > 0) {
      document.documentElement.style.setProperty("--inspector-w", `${this.#clampInspectorWidth(prefs.inspector_w)}px`);
      try { localStorage.setItem("almond_inspector_w", String(prefs.inspector_w)); } catch {}
    }
    if (Number.isFinite(prefs.think_lines) && prefs.think_lines >= 0) {
      this.#lastThinkLines = Math.max(0, Math.min(100, Math.round(prefs.think_lines)));
      this.#applyThinkLines(this.#lastThinkLines);
    }
    if (typeof prefs.sidebar_open === "boolean") {
      this.#store.set({ sidebarOpen: prefs.sidebar_open }, "layout");
      $("#app").classList.toggle("no-sidebar", !prefs.sidebar_open);
    }
    if (prefs.inspector_tab) {
      this.#store.set({ inspectorTab: prefs.inspector_tab }, "layout");
    }
    if (prefs.inspector_open === true) {
      this.#openInspector(prefs.inspector_tab || this.#store.get("inspectorTab"), false);
    } else if (prefs.inspector_open === false) {
      this.#store.set({ inspectorOpen: false }, "layout");
      $("#app").classList.add("no-inspector");
      $("#app").classList.remove("force-inspector");
      $("#btn-toggle-inspector").classList.remove("active");
    }
  }

  #clampSidebarWidth(w) {
    const maxW = Math.max(200, Math.min(520, Math.floor(window.innerWidth * 0.45)));
    return Math.min(maxW, Math.max(200, Math.round(w)));
  }

  #clampInspectorWidth(w) {
    const maxW = Math.max(300, Math.min(720, Math.floor(window.innerWidth * 0.55)));
    return Math.min(maxW, Math.max(300, Math.round(w)));
  }

  #initSidebarWidth() {
    try {
      const saved = Number(localStorage.getItem("almond_sidebar_w"));
      if (Number.isFinite(saved) && saved > 0) {
        document.documentElement.style.setProperty("--sidebar-w", `${this.#clampSidebarWidth(saved)}px`);
      }
    } catch {}
  }

  #initInspectorWidth() {
    try {
      const saved = Number(localStorage.getItem("almond_inspector_w"));
      if (Number.isFinite(saved) && saved > 0) {
        document.documentElement.style.setProperty("--inspector-w", `${this.#clampInspectorWidth(saved)}px`);
      }
    } catch {}
  }

  #initSidebarResizer() {
    const handle = $("#sidebar-resizer");
    if (!handle) return;
    const DEFAULT_W = 268;
    const app = $("#app");
    let startX = 0;
    let startW = DEFAULT_W;
    let dragging = false;

    const applyW = (w) => {
      const clamped = this.#clampSidebarWidth(w);
      document.documentElement.style.setProperty("--sidebar-w", `${clamped}px`);
      return clamped;
    };

    handle.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || app.classList.contains("no-sidebar")) return;
      e.preventDefault();
      dragging = true;
      startX = e.clientX;
      startW = $("#sidebar").getBoundingClientRect().width || DEFAULT_W;
      handle.setPointerCapture(e.pointerId);
      handle.classList.add("dragging");
      app.classList.add("resizing");
      document.body.classList.add("resizing");
    });

    handle.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      applyW(startW + (e.clientX - startX));
    });

    const endDrag = (e) => {
      if (!dragging) return;
      dragging = false;
      try { handle.releasePointerCapture(e.pointerId); } catch {}
      handle.classList.remove("dragging");
      app.classList.remove("resizing");
      document.body.classList.remove("resizing");
      const finalW = applyW(startW + (e.clientX - startX));
      try { localStorage.setItem("almond_sidebar_w", String(finalW)); } catch {}
      this.#savePrefs({ sidebar_w: finalW });
    };
    handle.addEventListener("pointerup", endDrag);
    handle.addEventListener("pointercancel", endDrag);

    handle.addEventListener("dblclick", () => {
      document.documentElement.style.setProperty("--sidebar-w", `${DEFAULT_W}px`);
      try { localStorage.removeItem("almond_sidebar_w"); } catch {}
      this.#savePrefs({ sidebar_w: null });
    });

    window.addEventListener("resize", () => {
      const cur = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--sidebar-w"));
      if (Number.isFinite(cur) && cur > 0) applyW(cur);
    });
  }

  #initInspectorResizer() {
    const handle = $("#inspector-resizer");
    if (!handle) return;
    const DEFAULT_W = 392;
    const app = $("#app");
    let startX = 0;
    let startW = DEFAULT_W;
    let dragging = false;

    const applyW = (w) => {
      const clamped = this.#clampInspectorWidth(w);
      document.documentElement.style.setProperty("--inspector-w", `${clamped}px`);
      return clamped;
    };

    handle.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || app.classList.contains("no-inspector")) return;
      e.preventDefault();
      dragging = true;
      startX = e.clientX;
      startW = $("#inspector").getBoundingClientRect().width || DEFAULT_W;
      handle.setPointerCapture(e.pointerId);
      handle.classList.add("dragging");
      app.classList.add("resizing");
      document.body.classList.add("resizing");
    });

    handle.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      applyW(startW - (e.clientX - startX));
    });

    const endDrag = (e) => {
      if (!dragging) return;
      dragging = false;
      try { handle.releasePointerCapture(e.pointerId); } catch {}
      handle.classList.remove("dragging");
      app.classList.remove("resizing");
      document.body.classList.remove("resizing");
      const finalW = applyW(startW - (e.clientX - startX));
      try { localStorage.setItem("almond_inspector_w", String(finalW)); } catch {}
      this.#savePrefs({ inspector_w: finalW });
    };
    handle.addEventListener("pointerup", endDrag);
    handle.addEventListener("pointercancel", endDrag);

    handle.addEventListener("dblclick", () => {
      document.documentElement.style.setProperty("--inspector-w", `${DEFAULT_W}px`);
      try { localStorage.removeItem("almond_inspector_w"); } catch {}
      this.#savePrefs({ inspector_w: null });
    });

    window.addEventListener("resize", () => {
      const cur = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--inspector-w"));
      if (Number.isFinite(cur) && cur > 0) applyW(cur);
    });
  }

  #applyThinkLines(n) {
    const lines = Math.max(0, Math.min(100, Math.round(Number(n) || 0)));
    document.documentElement.style.setProperty(
      "--think-max-h",
      lines > 0 ? `calc(${lines} * 1.5em + 4px)` : "none",
    );
    const tc = $("#stream-think-content");
    if (tc) tc.scrollTop = tc.scrollHeight;
  }

  #todoSig(todos) {
    return JSON.stringify((todos || []).map((x) => [x?.status || "pending", x?.content || ""]));
  }

  #renderTasksTabBadge() {
    const tab = $('[data-tab="tasks"]');
    if (!tab) return;
    let badge = tab.querySelector(".tab-badge");
    const sv = this.#store.get("server");
    const todos = sv?.tasks?.todo || [];
    const runningJobs = (sv?.tasks?.jobs || []).filter((j) => j.running).length;
    if (todos.length > 0) {
      const st = todoStats(todos);
      if (!badge) {
        badge = document.createElement("span");
        tab.appendChild(badge);
      }
      badge.className = `tab-badge ${st.allDone ? "done" : st.active ? "active" : ""}`;
      badge.textContent = `${st.done}/${st.total}`;
    } else if (runningJobs > 0) {
      if (!badge) {
        badge = document.createElement("span");
        tab.appendChild(badge);
      }
      badge.className = "tab-badge job";
      badge.textContent = String(runningJobs);
    } else if (badge) {
      badge.remove();
    }
  }

  #applyLang(code, rerender = true, persist = true) {
    setLang(code);
    if (persist) this.#savePrefs({ lang: getLang() });
    applyI18n(document);
    this.#renderTasksTabBadge();
    this.#renderSidebarFooter();
    this.#renderThemePicker();
    const sel = $("#lang-select");
    if (sel) sel.value = getLang();
    if (rerender) {
      this.#renderConn();
      this.#renderTopbar();
      this.#renderLoadBanner();
      this.#renderSessions();
      this.#lastGatesSig = "";
      this.#renderChat();
      this.#renderTasksStrip();
      this.#renderComposerState();
      if (this.#store.get("inspectorOpen")) this.#renderInspector();
      if (!$("#palette-modal").classList.contains("hidden")) this.#renderPaletteList();
      this.#managers?.rerender();
    }
  }

  async #bootstrap() {
    try {
      const [st, msgs, sess] = await Promise.all([
        api.get("/api/state"),
        api.get("/api/messages"),
        api.get("/api/sessions"),
      ]);
      this.#store.set({ server: st, pendingGates: st.pending_gates || [] }, "state");
      this.#applyUiPrefs(st.ui_prefs);
      this.#store.set({ messages: msgs.messages || [], autoScroll: true }, "messages");
      this.#store.set({ sessions: sess.sessions || [] }, "sessions");
      this.#syncArchivedMessages(st);
      this.#scrollToBottomDeferred();
    } catch (e) {
      this.#toast(t("toast_init_error", { err: e.message }), "err");
    }
  }

  #connect() {
    this.#disconnectSSE = connectSSE(
      {
        state: (st) => {
          this.#store.set({ server: st, pendingGates: st.pending_gates || [] }, "state");
        },
        messages: (d) => {
          this.#store.set({ messages: d.messages || [] }, "messages");
        },
        say: (d) => {
          if (!d?.text) return;
          const isErr = d.text.toLowerCase().startsWith("error");
          if (d.persist || (!isErr && d.text.length >= 180)) {
            const list = [...this.#store.get("notices"), d].slice(-5);
            this.#store.set({ notices: list }, "stream");
            this.#scrollToBottomDeferred();
          } else {
            this.#toast(d.text, isErr ? "err" : "");
          }
        },
        load_progress: (d) => {
          this.#store.set({ loadProgress: d?.done && !d?.error ? null : d }, "load");
          if (d?.error) this.#toast(t("toast_load_failed", { err: d.error }), "err");
          if (d?.done && !d?.error && d.model !== "router") {
            this.#toast(t("toast_loaded_model", { model: d.model, s: Math.round(d.elapsed) }), "ok");
          }
        },
        stream_start: (d) => {
          this.#store.set({
            stream: {
              model: d.model,
              orch_phase: d.orch_phase || "",
              reasoning: "",
              content: "",
              toolNote: d.toolNote || "",
              is_compact: Boolean(d.is_compact),
              startedAt: Date.now(),
            },
            liveTools: [],
            autoScroll: true,
          }, "stream");
          this.#scrollToBottomDeferred();
        },
        stream_note: (d) => {
          const cur = this.#store.get("stream");
          if (cur) {
            cur.toolNote = d?.note || "";
            this.#scheduleStreamRender();
          }
        },
        stream_delta: (d) => {
          const cur = this.#store.get("stream") || {
            model: this.#store.get("server")?.model || "",
            orch_phase: "",
            reasoning: "",
            content: "",
            toolNote: "",
            is_compact: false,
          };
          if (d.kind === "reasoning") cur.reasoning += d.text;
          else cur.content += d.text;
          if (!cur.is_compact) cur.toolNote = "";
          this.#scheduleStreamRender();
        },
        stream_tool_delta: (d) => {
          const cur = this.#store.get("stream");
          if (cur) {
            cur.toolNote = this.#formatStreamToolNote(d.name, d.bytes);
            this.#scheduleStreamRender();
          }
        },
        stream_end: (d) => {
          // Final message arrives in `messages` on turn_done / tool loop.
          // Update ctx_used / usage right away so multi-step agent turns keep the context pill live.
          const cur = this.#store.get("stream");
          const sv = this.#store.get("server");
          if (cur) {
            this.#store.set({ stream: null }, "stream");
          }
          if (sv && d && (typeof d.ctx_used === "number" || d.usage)) {
            this.#store.set({
              server: {
                ...sv,
                ctx_used: typeof d.ctx_used === "number" ? d.ctx_used : sv.ctx_used,
                max_context: d.max_context ?? sv.max_context,
                usage: d.usage ? { ...d.usage } : sv.usage,
              },
            }, "ctx");
          }
        },
        tool_start: (d) => {
          const list = [...this.#store.get("liveTools"), { ...d, output: null, is_error: false, done: false }];
          this.#store.set({ liveTools: list, autoScroll: true }, "stream");
          this.#scrollToBottomDeferred();
        },
        tool_end: (d) => {
          const list = this.#store.get("liveTools").map((t) =>
            t.id === d.id ? { ...t, output: d.output, is_error: d.is_error, done: true, elapsed: d.elapsed ?? null } : t
          );
          this.#store.set({ liveTools: list, autoScroll: true }, "stream");
          this.#scrollToBottomDeferred();
        },
        gate_open: (g) => {
          const cur = this.#store.get("pendingGates").filter((x) => x.gate_id !== g.gate_id);
          this.#store.set({ pendingGates: [...cur, g] }, "stream");
          this.#scrollToBottom(true);
        },
        gate_closed: (d) => {
          const cur = this.#store.get("pendingGates").filter((x) => x.gate_id !== d.gate_id);
          this.#store.set({ pendingGates: cur }, "stream");
        },
        orch_phase: () => this.#scheduleStreamRender(),
        tasks_changed: (tasks) => {
          const sv = this.#store.get("server");
          if (sv) {
            this.#store.set({ server: { ...sv, tasks } }, "tasks");
          }
        },
        todo_focus: () => {
          const todos = this.#store.get("server")?.tasks?.todo || [];
          this.#store.set({ todoDockDismissedSig: "" }, "change");
          if (todos.length > 0) {
            this.#store.set({ todoDockExpanded: true }, "tasks");
            this.#renderTasksStrip();
          } else {
            this.#openInspector("tasks");
          }
        },
        queue_changed: (d) => {
          const sv = this.#store.get("server");
          if (sv) {
            this.#store.set({ server: { ...sv, queue: d.queue || [] } }, "tasks");
          }
        },
        bg_sessions: (d) => {
          const sv = this.#store.get("server");
          if (sv && d?.bg_chats) {
            this.#store.set({ server: { ...sv, bg_chats: d.bg_chats } }, "sessions");
          }
        },
        bg_done: (d) => {
          const title = this.#formatSessionTitle(d?.title || d?.name || t("new_chat_untitled"));
          this.#toast(t("bg_chat_done", { title }), d?.stopped ? "" : "ok");
          this.#refreshSessions();
        },
        ctx_switched: (d) => {
          this.#lastStreamReasoning = d?.live_stream?.reasoning || "";
          this.#lastStreamContent = d?.live_stream?.content || "";
          this.#lastStreamToolsSig = "";
          this.#lastGatesSig = "";
          this.#store.set({
            stream: d?.live_stream || null,
            liveTools: Array.isArray(d?.live_tools) ? d.live_tools : [],
            notices: Array.isArray(d?.notices) ? d.notices : [],
            pendingGates: Array.isArray(d?.pending_gates) ? d.pending_gates : [],
            autoScroll: true,
          }, "stream");
          this.#renderNotices();
          this.#renderGates();
          this.#scrollToBottomDeferred();
        },
        turn_done: async (d) => {
          this.#store.resetTurnStreams();
          if (!d?.is_command) {
            this.#store.set({ autoScroll: true }, "scroll-internal");
            this.#scrollToBottomDeferred();
          }
          await this.#refreshSessions();
          if (this.#store.get("inspectorOpen")) {
            const tab = this.#store.get("inspectorTab");
            if (tab === "diff") this.#loadDiff();
            else if (tab === "git") this.#loadGit();
            else if (tab === "artifacts") this.#loadArtifacts();
          }
          if (d?.ok && !d?.stopped && !d?.is_command && this.#store.get("server")?.voice) {
            const msgs = this.#store.get("messages");
            const last = [...msgs].reverse().find((m) => m.role === "assistant" && m.text);
            if (last?.text) this.#playTts(last.text);
          }
        },
        term_data: (d) => {
          if (!d?.data || !this.#term) return;
          if (this.#termId && d.id && d.id !== this.#termId) return;
          this.#term.write(d.data);
        },
        term_exit: (d) => {
          if (!d?.id || d.id !== this.#termId) return;
          this.#termId = null;
          this.#setTermStatus(t("term_exited", { code: d.code ?? "?" }));
          if (this.#term) {
            this.#term.writeln(`\r\n\x1b[2m[${t("term_exited", { code: d.code ?? "?" })}]\x1b[0m`);
          }
        },
        open_tab: (d) => {
          if (d?.tab) {
            this.#openInspector(d.tab);
            if (d.tab === "diff" && d.query) this.#loadHistory(d.query);
          }
        },
        clear_view: () => {
          this.#lastStreamReasoning = "";
          this.#lastStreamContent = "";
          this.#lastStreamToolsSig = "";
          this.#lastGatesSig = "";
          this.#store.set({ notices: [] }, "notices");
          for (const id of ["chat-welcome", "chat-messages", "chat-stream", "chat-gates", "chat-notices"]) {
            const el = document.getElementById(id);
            if (el) el.innerHTML = "";
          }
        },
        play_tts: (d) => {
          if (d?.text) this.#playTts(d.text);
        },
        prefill_composer: (d) => {
          const ta = $("#composer-input");
          ta.value = d?.text || "";
          this.#autoGrow(ta);
          this.#saveCurrentDraft();
          ta.focus();
          if (d?.images?.length) {
            this.#store.set({
              attachments: d.images.map((u, i) => ({ kind: "image", name: `image-${i + 1}.png`, dataUrl: u })),
            }, "attachments");
          }
        },
        open_modal: (d) => {
          if (d?.modal === "free_gpu") {
            $("#free-gpu-modal").classList.remove("hidden");
            $("#free-gpu-cmd")?.focus();
          }
        },
        sessions_changed: async () => {
          await this.#refreshSessions();
        },
        copy_text: async (d) => {
          if (d?.text && navigator.clipboard?.writeText) {
            try {
              await navigator.clipboard.writeText(d.text);
              this.#toast(t("toast_copied_msg"), "ok");
            } catch {}
          }
        },
        docs_changed: () => {
          if (this.#store.get("inspectorTab") === "tasks") this.#loadDocs();
        },
        download_progress: (job) => {
          this.#managers?.onDownloadProgress(job);
        },
      },
      (status) => this.#store.set({ conn: status }, "conn"),
    );
  }

  #bindStoreListeners() {
    this.#store.on("conn", () => this.#renderConn());
    this.#store.on("state", () => {
      this.#renderConn();
      this.#renderTopbar();
      this.#renderSidebarFooter();
      this.#renderTasksStrip();
      this.#renderTasksTabBadge();
      this.#renderComposerState();
      if (!this.#store.get("stream") && !(this.#store.get("liveTools") || []).length) {
        this.#renderStream();
      }
      const sv = this.#store.get("server");
      const showThink = Boolean(sv?.show_thinking ?? !(sv?.agent));
      if (this.#lastShowThinking !== null && showThink !== this.#lastShowThinking) {
        const box = $("#stream-think-box");
        if (box) {
          box.classList.toggle("open", showThink);
          if (showThink) {
            const tc = $("#stream-think-content");
            if (tc) tc.scrollTop = tc.scrollHeight;
          }
        }
      }
      this.#lastShowThinking = showThink;
      const tl = Number.isFinite(Number(sv?.think_lines)) ? Math.max(0, Number(sv.think_lines)) : 12;
      if (tl !== this.#lastThinkLines) {
        this.#lastThinkLines = tl;
        this.#applyThinkLines(tl);
      }
      const optsSig = `${sv?.show_thinking ?? !(sv?.agent)}|${sv?.verbose ?? false}|${sv?.has_tts ?? false}|${!(sv?.busy) && !(this.#store.get("pendingGates") || []).length}`;
      if (this.#lastMsgOptsSig && optsSig !== this.#lastMsgOptsSig) {
        this.#renderArchived();
        this.#renderMessages();
      }
      this.#lastMsgOptsSig = optsSig;
      this.#syncDraftForServer(sv);
      this.#renderSubViewBanner();
      this.#syncArchivedMessages(sv);
      this.#renderGates();
      this.#renderWelcome();
      if (this.#store.get("inspectorOpen") && this.#store.get("inspectorTab") !== "monitor") {
        this.#renderInspector();
      }
    });
    this.#store.on("messages", () => {
      this.#renderMessages();
      this.#renderWelcome();
      if (this.#store.get("inspectorOpen") && this.#store.get("inspectorTab") === "artifacts") {
        this.#loadArtifacts();
      }
      if (this.#store.get("autoScroll")) this.#scrollToBottom(false);
    });
    this.#store.on("stream", () => {
      this.#renderStream();
      this.#renderGates();
      this.#renderNotices();
      this.#renderWelcome();
    });
    this.#store.on("notices", () => this.#renderNotices());
    this.#store.on("sessions", () => this.#renderSessions());
    this.#store.on("load", () => {
      this.#renderLoadBanner();
      this.#renderStream();
    });
    this.#store.on("tasks", () => {
      this.#renderTasksStrip();
      this.#renderTasksTabBadge();
      if (this.#store.get("inspectorOpen") && this.#store.get("inspectorTab") === "tasks") {
        this.#renderInspector();
      }
    });
    this.#store.on("metrics", () => {
      if (this.#store.get("inspectorOpen") && this.#store.get("inspectorTab") === "monitor") {
        this.#renderInspector();
      }
    });
    this.#store.on("ctx", () => this.#renderCtxPill());
    this.#store.on("attachments", () => this.#renderAttachments());
  }

  #bindElements() {
    // Theme, language & layout
    const langSel = $("#lang-select");
    if (langSel) {
      langSel.innerHTML = SUPPORTED_LANGS
        .map((l) => `<option value="${escapeHtml(l.code)}" title="${escapeHtml(l.label)}">${escapeHtml(l.short)}</option>`)
        .join("");
      langSel.value = getLang();
      langSel.addEventListener("change", (e) => this.#applyLang(e.target.value, true));
    }
    $("#btn-theme").addEventListener("click", () => this.#toggleDarkLightTheme());
    this.#renderThemePicker();
    $("#theme-picker-grid")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-pick-theme]");
      if (btn) this.#applyTheme(btn.dataset.pickTheme);
    });
    $("#font-size-seg")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-font-size]");
      if (btn) this.#applyFontSize(Number(btn.dataset.fontSize), true);
    });
    $("#btn-toggle-sidebar").addEventListener("click", () => this.#toggleSidebar());
    this.#initSidebarResizer();
    this.#initInspectorResizer();
    $("#btn-toggle-inspector").addEventListener("click", () => this.#toggleInspector());
    $("#btn-toggle-terminal")?.addEventListener("click", () => this.#toggleTerminal());
    $("#btn-term-close")?.addEventListener("click", () => this.#toggleTerminal(false));
    $("#btn-term-clear")?.addEventListener("click", () => { this.#term?.clear(); this.#term?.focus(); });
    $("#btn-term-restart")?.addEventListener("click", () => this.#startTermSession(true));
    $("#btn-term-cwd")?.addEventListener("click", () => this.#cdTermToWorkspace());
    this.#initTerminalResizer();
    $("#ctx-pill").addEventListener("click", () => this.#openInspector("monitor"));
    $("#btn-palette").addEventListener("click", () => this.#openPalette());
    $("#btn-managers")?.addEventListener("click", () => this.#managers?.open("models"));
    $("#btn-settings")?.addEventListener("click", () => this.#openSettingsModal("appearance"));
    $("#btn-conn-settings")?.addEventListener("click", () => this.#openSettingsModal("server"));
    $("#settings-tabs")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-settings-tab]");
      if (btn) this.#setSettingsTab(btn.dataset.settingsTab);
    });

    // Server Settings modal
    $("#srv-url-input")?.addEventListener("input", () => this.#syncServerUrlPreview(true));
    $("#srv-port-input")?.addEventListener("input", () => this.#syncServerUrlPreview(false));
    $("#btn-srv-key-toggle")?.addEventListener("click", () => {
      const inp = $("#srv-key-input");
      const btn = $("#btn-srv-key-toggle");
      if (!inp || !btn) return;
      const show = inp.type === "password";
      inp.type = show ? "text" : "password";
      btn.textContent = show ? t("srv_key_hide") : t("srv_key_show");
    });
    $("#btn-srv-key-clear")?.addEventListener("click", () => {
      this.#srvClearKey = true;
      const inp = $("#srv-key-input");
      if (inp) {
        inp.value = "";
        inp.placeholder = t("srv_key_ph");
      }
      $("#srv-key-saved").textContent = "";
      $("#btn-srv-key-clear").classList.add("hidden");
      this.#toast(t("srv_key_cleared"));
    });
    $("#btn-srv-datadir-pick")?.addEventListener("click", async () => {
      try {
        const cur = $("#srv-datadir-input")?.value?.trim() || undefined;
        const r = await api.post("/api/fs/pick-dir", { start: cur, title: t("srv_datadir_label") });
        if (r.path) {
          $("#srv-datadir-input").value = r.path;
        }
      } catch (err) {
        this.#toast(err.message, "err");
      }
    });
    $("#srv-mode-seg")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-srv-mode]");
      if (!btn) return;
      this.#setServerModeUI(btn.dataset.srvMode);
    });
    $("#btn-srv-modelsdir-pick")?.addEventListener("click", async () => {
      try {
        const cur = $("#srv-modelsdir-input")?.value?.trim() || undefined;
        const r = await api.post("/api/fs/pick-dir", { start: cur, title: t("srv_modelsdir_label") });
        if (r.path) {
          $("#srv-modelsdir-input").value = r.path;
          this.#syncModelsDirHint();
        }
      } catch (err) {
        this.#toast(err.message, "err");
      }
    });
    $("#btn-srv-modelsdir-reset")?.addEventListener("click", () => {
      const inp = $("#srv-modelsdir-input");
      if (inp) inp.value = "";
      this.#syncModelsDirHint();
    });
    $("#srv-modelsdir-input")?.addEventListener("input", () => this.#syncModelsDirHint());
    $("#btn-srv-autostart")?.addEventListener("click", () => {
      this.#srvAutoStart = !this.#srvAutoStart;
      const btn = $("#btn-srv-autostart");
      if (btn) {
        btn.classList.toggle("on", this.#srvAutoStart);
        btn.setAttribute("aria-pressed", this.#srvAutoStart ? "true" : "false");
      }
    });
    $("#btn-srv-test")?.addEventListener("click", () => this.#testServerSettings());
    $("#btn-srv-save")?.addEventListener("click", () => this.#saveServerSettings());
    $("#btn-srv-reset")?.addEventListener("click", () => this.#resetServerSettings());

    // Sidebar actions
    $("#btn-new-chat").addEventListener("click", () => this.#newChat());
    $("#btn-export-chat").addEventListener("click", () => this.#exportChat());
    $("#session-search").addEventListener("input", () => this.#renderSessions());
    $("#btn-pick-cwd").addEventListener("click", async () => {
      const r = await api.post("/api/fs/pick-dir", { title: t("dlg_cwd") });
      if (r.path) {
        await api.post("/api/settings", { cwd: r.path });
        this.#toast(t("toast_cwd_changed", { path: r.path }), "ok");
        this.#store.set({ gitDiffs: new Map() }, "change");
        const tab = this.#store.get("inspectorTab");
        if (this.#store.get("inspectorOpen") && tab === "git") this.#loadGit();
        else if (this.#store.get("inspectorOpen") && tab === "artifacts") this.#loadArtifacts();
      }
    });
    $("#btn-open-cwd")?.addEventListener("click", async () => {
      try {
        await api.post("/api/fs/open-dir");
      } catch (err) {
        this.#toast(err.message, "err");
      }
    });

    $("#sub-view-banner")?.addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-sub-action]");
      if (!btn) return;
      const act = btn.dataset.subAction;
      try {
        if (act === "back") {
          await api.post("/api/sessions/open-sub", { sub_id: "" });
        } else if (act === "resume") {
          const parent = btn.dataset.subParent || "";
          const subId = btn.dataset.subId || "";
          const ta = $("#composer-input");
          const note = ta ? ta.value.trim() : "";
          await api.post("/api/sessions/resume-sub", { parent, sub_id: subId, note });
          if (note && ta) {
            ta.value = "";
            this.#autoGrow(ta);
            this.#saveCurrentDraft();
          }
        } else if (act === "open-live") {
          const parent = btn.dataset.subParent || "";
          await api.post("/api/sessions/open-sub", { parent, sub_id: "live" });
        }
        await this.#refreshSessions();
        this.#scrollToBottomDeferred();
      } catch (err) {
        this.#toast(err.message, "err");
      }
    });

    $("#session-list").addEventListener("click", async (e) => {
      const subItem = e.target.closest("[data-sub-id]");
      if (subItem) {
        const parent = subItem.dataset.subParent || "";
        const subId = subItem.dataset.subId || "";
        try {
          this.#store.set({ autoScroll: true }, "scroll-internal");
          await api.post("/api/sessions/open-sub", { parent, sub_id: subId });
          await this.#refreshSessions();
          this.#scrollToBottomDeferred();
        } catch (err) {
          if (err.status === 423) {
            this.#openUnlockModal({ kind: "open-sub", name: parent, subId, title: this.#formatSessionTitle(parent) });
          } else {
            this.#toast(err.message, "err");
          }
        }
        return;
      }
      const btn = e.target.closest("[data-sess-act]");
      const item = e.target.closest("[data-sess-name], [data-bg-ctx]");
      if (!item) return;
      const name = item.dataset.sessName;
      if (btn) {
        e.stopPropagation();
        const act = btn.dataset.sessAct;
        if (act === "delete") {
          if (!confirm(t("delete_chat_confirm", { name }))) return;
          try {
            await api.post("/api/sessions/delete", { name });
            this.#deleteDraft(`s:${name}`);
            if (this.#activeDraftKey === `s:${name}`) {
              const ta = $("#composer-input");
              if (ta) { ta.value = ""; this.#autoGrow(ta); }
              this.#activeDraftKey = "__new__";
            }
            this.#refreshSessions();
          } catch (err) {
            if (err.status === 423) {
              this.#openUnlockModal({ kind: "delete", name, title: this.#formatSessionTitle(name) });
            } else {
              this.#toast(err.message, "err");
            }
          }
        } else if (act === "lock") {
          const s = (this.#store.get("sessions") || []).find((x) => x.name === name);
          this.#openChatLockModal(s || { name, locked: false, active: false, unlocked: false });
        } else if (act === "rename") {
          const next = prompt(t("rename_chat_prompt"), name);
          if (next && next.trim()) {
            const ren = await api.post("/api/sessions/rename", { name: next.trim() });
            if (ren?.ok && ren.name && ren.name !== name) {
              this.#renameDraft(`s:${name}`, `s:${ren.name}`);
              if (this.#activeDraftKey === `s:${name}`) this.#activeDraftKey = `s:${ren.name}`;
            }
            this.#refreshSessions();
          }
        }
        return;
      }
      const bgCtxId = item.dataset.bgCtx;
      if (bgCtxId) {
        try {
          this.#store.set({ todoDockExpanded: false, todoDockDismissedSig: "", autoScroll: true }, "notices");
          await api.post("/api/sessions/switch-ctx", { ctx_id: bgCtxId });
          await this.#refreshSessions();
          this.#scrollToBottomDeferred();
        } catch (err) {
          if (err.status === 423) {
            const label = err.data?.name || name || bgCtxId;
            this.#openUnlockModal({ kind: "switch-ctx", ctxId: bgCtxId, name: label, title: this.#formatSessionTitle(label) });
          } else {
            this.#toast(err.message, "err");
          }
        }
        return;
      }
      const sv = this.#store.get("server");
      if (sv?.name === name) {
        if (sv?.sub_view) {
          try {
            await api.post("/api/sessions/open-sub", { sub_id: "" });
            await this.#refreshSessions();
            this.#scrollToBottomDeferred();
          } catch (err) {
            this.#toast(err.message, "err");
          }
        }
        return;
      }
      try {
        this.#store.set({ notices: [], todoDockExpanded: false, todoDockDismissedSig: "", autoScroll: true }, "notices");
        await api.post("/api/sessions/load", { name, background: true });
        await this.#refreshSessions();
        this.#scrollToBottomDeferred();
      } catch (err) {
        if (err.status === 423) {
          this.#openUnlockModal({ kind: "load", name, title: this.#formatSessionTitle(name) });
        } else {
          this.#toast(err.message, "err");
        }
      }
    });

    // Topbar selectors & mode pills
    $("#model-select").addEventListener("change", async (e) => {
      const model = e.target.value;
      if (!model) return;
      try {
        await api.post("/api/models/pick", { model });
      } catch (err) {
        this.#toast(err.message, "err");
        this.#renderTopbar();
      }
    });

    $("#think-select").addEventListener("change", async (e) => {
      const level = e.target.value || null;
      try {
        await api.post("/api/models/think", { level });
      } catch (err) {
        this.#toast(err.message, "err");
      }
    });

    $("#mode-pills").addEventListener("click", async (e) => {
      const pill = e.target.closest("[data-pill]");
      if (!pill) return;
      const key = pill.dataset.pill;
      const sv = this.#store.get("server");
      if (!sv) return;
      try {
        if (key === "orch") {
          if (!sv.orch?.planner || !sv.orch?.executor) {
            this.#openInspector("orch");
            this.#toast(t("toast_select_orch_models"));
            return;
          }
          await api.post("/api/orch", { enabled: !sv.orch.enabled });
        } else {
          await api.post("/api/settings", { [key]: !sv[key] });
        }
      } catch (err) {
        this.#toast(err.message, "err");
      }
    });

    // Chat scroll tracking
    const scrollEl = $("#chat-scroll");
    scrollEl.addEventListener("scroll", () => {
      const dist = scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight;
      const near = dist < 110;
      this.#store.set({ autoScroll: near }, "scroll-internal");
      $("#btn-jump-bottom").classList.toggle("hidden", near);
    });
    $("#btn-jump-bottom").addEventListener("click", () => this.#scrollToBottom(true));

    // Chat stream delegation
    $("#chat-inner").addEventListener("click", (e) => this.#handleChatClick(e));
    $("#chat-inner").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && e.target.dataset.gateInput) {
        const gid = e.target.dataset.gateInput;
        const g = this.#store.get("pendingGates").find((x) => x.gate_id === gid);
        if (!g) return;
        e.preventDefault();
        if (g.gate_type === "ask_user") {
          this.#respondGate(gid, { answer: e.target.value });
        } else {
          this.#respondGate(gid, { decision: "n", note: e.target.value });
        }
      } else if (e.key === "Enter" && e.target.dataset.savedAskInput) {
        const val = (e.target.value || "").trim();
        if (!val) return;
        e.preventDefault();
        this.#sendSavedAskAnswer(val);
      }
    });

    // Active tasks strip
    $("#tasks-strip").addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-strip-act]");
      if (!btn) return;
      const act = btn.dataset.stripAct;
      const id = btn.dataset.stripId;
      if (act === "todo-dismiss") {
        e.stopPropagation();
        const todos = this.#store.get("server")?.tasks?.todo || [];
        this.#store.set({ todoDockDismissedSig: this.#todoSig(todos), todoDockExpanded: false }, "tasks");
        return;
      } else if (act === "todo-clear") {
        e.stopPropagation();
        await api.post("/api/todo/clear");
        this.#store.set({ todoDockExpanded: false, todoDockDismissedSig: "" }, "tasks");
        return;
      } else if (act === "todo-toggle") {
        this.#store.set({ todoDockExpanded: !this.#store.get("todoDockExpanded") }, "tasks");
        if (this.#store.get("autoScroll")) this.#scrollToBottomDeferred();
        return;
      }
      if (act === "q-drop") await api.post("/api/queue/drop", { id });
      else if (act === "q-now") await api.post("/api/queue/send-now", { id });
      else if (act === "q-edit") {
        const r = await api.post("/api/queue/edit", { id });
        if (r.item?.text) {
          const ta = $("#composer-input");
          ta.value = r.item.text;
          this.#autoGrow(ta);
          ta.focus();
        }
      } else if (act === "q-clear") await api.post("/api/queue/clear");
      else if (act === "job-stop") await api.post(`/api/jobs/${id}/stop`);
      else if (act === "sched-stop") await api.post("/api/schedule/stop", { target: id });
    });

    // Composer
    const ta = $("#composer-input");
    ta.addEventListener("input", () => {
      this.#autoGrow(ta);
      this.#saveCurrentDraft();
      this.#updateSlashMenu();
    });
    window.addEventListener("beforeunload", () => this.#saveCurrentDraft());
    window.addEventListener("pagehide", () => this.#saveCurrentDraft());
    ta.addEventListener("keydown", (e) => this.#handleComposerKeydown(e));
    ta.addEventListener("paste", (e) => this.#handlePaste(e));

    const composer = $("#composer");
    composer.addEventListener("dragover", (e) => {
      e.preventDefault();
      composer.classList.add("dragover");
    });
    composer.addEventListener("dragleave", () => composer.classList.remove("dragover"));
    composer.addEventListener("drop", (e) => {
      e.preventDefault();
      composer.classList.remove("dragover");
      if (e.dataTransfer?.files?.length) this.#addFiles(e.dataTransfer.files);
    });

    $("#btn-send").addEventListener("click", () => this.#send(false));
    $("#btn-send-now").addEventListener("click", () => this.#send(true));
    $("#btn-stop").addEventListener("click", async () => {
      await api.post("/api/chat/stop");
    });
    $("#btn-attach").addEventListener("click", () => $("#file-picker").click());
    $("#file-picker").addEventListener("change", (e) => {
      if (e.target.files?.length) this.#addFiles(e.target.files);
      e.target.value = "";
    });
    $("#btn-mic").addEventListener("click", () => this.#toggleMic());
    $("#audio-picker").addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) this.#transcribeFile(f);
      e.target.value = "";
    });
    $("#btn-stop-audio").addEventListener("click", () => this.#stopAudio());

    $("#attachments-row").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-att-rm]");
      if (!btn) return;
      const idx = Number(btn.dataset.attRm);
      const list = [...this.#store.get("attachments")];
      list.splice(idx, 1);
      this.#store.set({ attachments: list }, "attachments");
    });

    $("#slash-menu").addEventListener("click", (e) => {
      const mItem = e.target.closest("[data-mention-path]");
      if (mItem) {
        this.#pickMention(mItem.dataset.mentionPath);
        return;
      }
      const item = e.target.closest("[data-slash-cmd]");
      if (!item) return;
      const cmd = item.dataset.slashCmd;
      ta.value = `/${cmd} `;
      this.#hideSlashMenu();
      ta.focus();
    });

    // Inspector tabs & events
    $("#insp-tabs").addEventListener("click", (e) => {
      const tab = e.target.closest("[data-tab]");
      if (!tab) return;
      this.#openInspector(tab.dataset.tab);
    });
    $("#insp-body").addEventListener("click", (e) => this.#handleInspectorClick(e));
    $("#insp-body").addEventListener("change", (e) => this.#handleInspectorChange(e));
    $("#insp-body").addEventListener("input", (e) => {
      if (e.target.id === "art-search") {
        const val = e.target.value;
        const pos = e.target.selectionStart;
        this.#store.set({ artifactSearch: val }, "change");
        this.#renderInspector();
        const inp = $("#art-search");
        if (inp) { inp.focus(); try { inp.setSelectionRange(pos, pos); } catch {} }
      }
    });
    $("#art-controls")?.addEventListener("click", (e) => this.#handleArtifactControl(e));
    $("#ref-art-search")?.addEventListener("input", () => this.#renderRefArtifacts());
    $("#ref-art-list")?.addEventListener("click", (e) => this.#handleRefArtifactClick(e));
    this.#initArtifactContextMenu();
    document.addEventListener("click", (e) => {
      const link = e.target.closest("a[href]");
      if (!link || link.hasAttribute("data-preview-path")) return;
      const href = link.getAttribute("href") || "";
      if (!/^https?:\/\//i.test(href)) return;
      e.preventDefault();
      api.post("/api/url/open", { url: href }).catch((err) => this.#toast(err.message, "err"));
    });
    $("#btn-art-maximize")?.addEventListener("click", () => this.#toggleArtifactMaximize());
    $(".artifact-modal-head")?.addEventListener("dblclick", (e) => {
      if (!e.target.closest("button")) this.#toggleArtifactMaximize();
    });
    this.#initArtifactResize();

    // Modals & Command Palette
    $$("[data-close-modal]").forEach((btn) =>
      btn.addEventListener("click", () => $(`#${btn.dataset.closeModal}`).classList.add("hidden"))
    );
    $$(".modal-backdrop").forEach((bd) =>
      bd.addEventListener("click", (e) => {
        if (e.target === bd) bd.classList.add("hidden");
      })
    );
    $("#btn-confirm-revert").addEventListener("click", async () => {
      $("#revert-modal").classList.add("hidden");
      try {
        const r = await api.post("/api/revert");
        this.#toast(r.message || "Reverted", r.ok ? "ok" : "err");
        this.#loadDiff();
      } catch (err) {
        this.#toast(err.message, "err");
      }
    });
    $("#btn-unlock-chat-ok").addEventListener("click", () => this.#submitUnlockModal());
    $("#unlock-chat-pw").addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); this.#submitUnlockModal(); }
    });
    $("#btn-chat-lock-save").addEventListener("click", () => this.#submitChatLock("set"));
    $("#btn-chat-lock-remove").addEventListener("click", () => this.#submitChatLock("remove"));
    $("#btn-chat-lock-now").addEventListener("click", () => this.#submitChatLock("lock"));
    ["#chat-lock-cur", "#chat-lock-new", "#chat-lock-confirm"].forEach((sel) => {
      $(sel).addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); this.#submitChatLock("set"); }
      });
    });
    $("#btn-confirm-free-gpu").addEventListener("click", async () => {
      const cmd = $("#free-gpu-cmd").value.trim();
      $("#free-gpu-modal").classList.add("hidden");
      try {
        await api.post("/api/models/free", { command: cmd });
      } catch (err) {
        this.#toast(err.message, "err");
      }
    });

    $("#btn-mm-load-saved").addEventListener("click", () => {
      const saved = this.#store.get("server")?.chat_saved_model;
      this.#resolveMismatch({ target_model: saved });
    });
    $("#btn-mm-keep-current").addEventListener("click", () => {
      this.#resolveMismatch({ keep_current_model: true });
    });
    $("#btn-mm-load-other").addEventListener("click", () => {
      const picked = $("#mm-other-select").value;
      if (picked) this.#resolveMismatch({ target_model: picked });
    });

    $("#palette-input").addEventListener("input", () => this.#renderPaletteList());
    $("#palette-input").addEventListener("keydown", (e) => this.#handlePaletteKey(e));
    $("#palette-list").addEventListener("click", (e) => {
      const item = e.target.closest("[data-pal-idx]");
      if (item) this.#runPaletteItem(Number(item.dataset.palIdx));
    });

    // Global keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        this.#openPalette();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "b") {
        e.preventDefault();
        this.#toggleSidebar();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "i") {
        e.preventDefault();
        this.#toggleInspector();
      } else if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && (e.key === "`" || e.code === "Backquote")) {
        e.preventDefault();
        this.#toggleTerminal();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "n") {
        e.preventDefault();
        this.#newChat();
      } else if (e.key === "Escape") {
        this.#hideArtifactContextMenu();
        const openModals = $$(".modal-backdrop:not(.hidden)");
        if (openModals.length) {
          openModals.forEach((m) => m.classList.add("hidden"));
        } else if (!$("#slash-menu").classList.contains("hidden")) {
          this.#hideSlashMenu();
        } else if (this.#store.get("server")?.busy) {
          api.post("/api/chat/stop");
        }
      } else if ((e.ctrlKey || e.metaKey) && !$("#artifact-modal")?.classList.contains("hidden")) {
        if (e.key === "+" || e.key === "=") {
          e.preventDefault();
          this.#stepArtifactZoom(1);
        } else if (e.key === "-" || e.key === "_") {
          e.preventDefault();
          this.#stepArtifactZoom(-1);
        } else if (e.key === "0") {
          e.preventDefault();
          this.#setArtifactZoom(100);
        }
      }
    });
  }

  static #THEMES = [
    { id: "dark", label: "Almond Dark", mode: "dark", bg: "#0f1115", card: "#1a1e27", accent: "#e5a158", text: "#e8ecf4", term: { background: "#0d1016", foreground: "#e4e7ee", cursor: "#e5a158", selectionBackground: "rgba(229, 161, 88, 0.28)" } },
    { id: "light", label: "Almond Light", mode: "light", bg: "#f6f7f9", card: "#ffffff", accent: "#b86c1f", text: "#181c24", term: { background: "#f8f9fb", foreground: "#1e232e", cursor: "#c97a22", selectionBackground: "rgba(229, 161, 88, 0.30)" } },
    { id: "midnight", label: "Midnight", mode: "dark", bg: "#070b14", card: "#11192b", accent: "#38bdf8", text: "#eaf0fa", term: { background: "#050810", foreground: "#eaf0fa", cursor: "#38bdf8", selectionBackground: "rgba(56, 189, 248, 0.28)" } },
    { id: "tokyo", label: "Tokyo Night", mode: "dark", bg: "#16161e", card: "#202332", accent: "#7aa2f7", text: "#c0caf5", term: { background: "#12131a", foreground: "#c0caf5", cursor: "#7aa2f7", selectionBackground: "rgba(122, 162, 247, 0.28)" } },
    { id: "catppuccin", label: "Catppuccin", mode: "dark", bg: "#181825", card: "#242438", accent: "#cba6f7", text: "#cdd6f4", term: { background: "#11111b", foreground: "#cdd6f4", cursor: "#cba6f7", selectionBackground: "rgba(203, 166, 247, 0.28)" } },
    { id: "nord", label: "Nord", mode: "dark", bg: "#242933", card: "#343b49", accent: "#88c0d0", text: "#eceff4", term: { background: "#1d2129", foreground: "#eceff4", cursor: "#88c0d0", selectionBackground: "rgba(136, 192, 208, 0.28)" } },
    { id: "gruvbox", label: "Gruvbox", mode: "dark", bg: "#1d2021", card: "#282828", accent: "#fe8019", text: "#ebdbb2", term: { background: "#17191a", foreground: "#ebdbb2", cursor: "#fe8019", selectionBackground: "rgba(254, 128, 25, 0.28)" } },
    { id: "paper", label: "Warm Paper", mode: "light", bg: "#f5f0e6", card: "#fffdf8", accent: "#b5532a", text: "#2a241c", term: { background: "#ede7d9", foreground: "#2a241c", cursor: "#b5532a", selectionBackground: "rgba(181, 83, 42, 0.24)" } },
  ];

  #themeInfo(theme) {
    return AlmondApp.#THEMES.find((x) => x.id === theme) || AlmondApp.#THEMES[0];
  }

  #toggleDarkLightTheme() {
    const cur = this.#themeInfo(this.#store.get("theme"));
    const targetKey = cur.mode === "light" ? "almond_last_dark" : "almond_last_light";
    const fallback = cur.mode === "light" ? "dark" : "light";
    let saved = fallback;
    try { saved = localStorage.getItem(targetKey) || fallback; } catch {}
    const info = this.#themeInfo(saved);
    this.#applyTheme(info.mode === cur.mode ? fallback : info.id);
  }

  #renderThemePicker() {
    const grid = $("#theme-picker-grid");
    if (!grid) return;
    const cur = this.#themeInfo(this.#store.get("theme")).id;
    grid.innerHTML = AlmondApp.#THEMES.map((th) => {
      const active = th.id === cur;
      return (
        `<button type="button" class="theme-card ${active ? "active" : ""}" role="radio" aria-checked="${active}" data-pick-theme="${th.id}" title="${escapeHtml(th.label)}">` +
        `<div class="theme-swatch" style="background:${th.bg}">` +
        `<div class="theme-swatch-bar">` +
        `<span class="theme-swatch-dot" style="background:${th.accent}"></span>` +
        `<span class="theme-swatch-line" style="width:45%;background:${th.text};opacity:0.65"></span>` +
        `</div>` +
        `<div style="background:${th.card};border-radius:4px;padding:4px 5px;display:flex;flex-direction:column;gap:3px">` +
        `<span class="theme-swatch-line" style="width:72%;background:${th.text};opacity:0.8"></span>` +
        `<span class="theme-swatch-line" style="width:48%;background:${th.accent}"></span>` +
        `</div></div>` +
        `<div class="theme-card-meta">` +
        `<span class="theme-card-name">${escapeHtml(th.label)}</span>` +
        (active ? `<span class="theme-card-check">✓</span>` : `<span class="dim" style="font-size:10px">${escapeHtml(t(th.mode === "light" ? "theme_mode_light" : "theme_mode_dark"))}</span>`) +
        `</div></button>`
      );
    }).join("");
  }

  #initFontSize() {
    let saved = 14;
    try {
      const n = Number(localStorage.getItem("almond_font_size"));
      if (Number.isFinite(n) && n >= 11 && n <= 20) saved = Math.round(n);
    } catch {}
    this.#applyFontSize(saved, false);
  }

  #applyFontSize(size, persist = true) {
    const n = Math.max(11, Math.min(20, Math.round(Number(size) || 14)));
    document.documentElement.style.setProperty("--text-size", `${n}px`);
    try { localStorage.setItem("almond_font_size", String(n)); } catch {}
    $$("#font-size-seg [data-font-size]").forEach((btn) => {
      const active = Number(btn.dataset.fontSize) === n;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-checked", active ? "true" : "false");
    });
    if (this.#term) {
      this.#term.options.fontSize = Math.max(10, Math.min(18, n - 1));
      this.#fitTerminal(true);
    }
    if (persist) this.#savePrefs({ font_size: n });
  }

  #applyTheme(theme, persist = true) {
    const info = this.#themeInfo(theme);
    const id = info.id;
    document.documentElement.dataset.theme = id;
    try {
      localStorage.setItem("almond_theme", id);
      localStorage.setItem(info.mode === "light" ? "almond_last_light" : "almond_last_dark", id);
    } catch {}
    this.#store.set({ theme: id }, "theme");
    this.#renderThemePicker();
    if (this.#term) this.#term.options.theme = this.#termTheme(id);
    if (persist) this.#savePrefs({ theme: id });
  }

  #termTheme(theme) {
    const info = this.#themeInfo(theme);
    if (info.mode === "light") {
      return {
        ...info.term,
        black: "#1e232e",
        red: "#c93b3b",
        green: "#257a49",
        yellow: "#9f6c10",
        blue: "#2a62b5",
        magenta: "#8a42b0",
        cyan: "#1e7a8c",
        white: "#e2e6ee",
        brightBlack: "#667085",
        brightRed: "#dc4a4a",
        brightGreen: "#2f945a",
        brightYellow: "#b87f14",
        brightBlue: "#3676d4",
        brightMagenta: "#a055c9",
        brightCyan: "#2893a8",
        brightWhite: "#11151d",
      };
    }
    return {
      ...info.term,
      black: "#1a1f2b",
      red: "#f06d6d",
      green: "#56c989",
      yellow: "#e5b558",
      blue: "#6ea8fe",
      magenta: "#c28cf0",
      cyan: "#5cc8d7",
      white: "#d0d5e0",
      brightBlack: "#5f687a",
      brightRed: "#ff8888",
      brightGreen: "#73dc9f",
      brightYellow: "#f2c972",
      brightBlue: "#8dbdff",
      brightMagenta: "#d4a6ff",
      brightCyan: "#7ad9e6",
      brightWhite: "#f4f6fa",
    };
  }

  #setTermStatus(text) {
    const el = $("#term-status");
    if (el) el.textContent = text || "";
  }

  #initTerminalResizer() {
    try {
      const saved = Number(localStorage.getItem("almond_term_h"));
      if (Number.isFinite(saved) && saved >= 140) {
        document.documentElement.style.setProperty("--term-h", `${Math.min(Math.round(window.innerHeight * 0.68), Math.round(saved))}px`);
      }
    } catch {}
    const resizer = $("#term-resizer");
    const dock = $("#terminal-dock");
    if (!resizer || !dock) return;
    resizer.addEventListener("dblclick", () => {
      document.documentElement.style.setProperty("--term-h", "260px");
      try { localStorage.setItem("almond_term_h", "260"); } catch {}
      this.#fitTerminal();
    });
    resizer.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      const startY = e.clientY;
      const startH = dock.getBoundingClientRect().height;
      let lastH = startH;
      resizer.classList.add("dragging");
      try { resizer.setPointerCapture(e.pointerId); } catch {}
      const onMove = (ev) => {
        const dy = startY - ev.clientY;
        const maxH = Math.max(200, Math.round(window.innerHeight * 0.68));
        lastH = Math.max(140, Math.min(maxH, Math.round(startH + dy)));
        document.documentElement.style.setProperty("--term-h", `${lastH}px`);
      };
      const onUp = () => {
        resizer.classList.remove("dragging");
        resizer.removeEventListener("pointermove", onMove);
        resizer.removeEventListener("pointerup", onUp);
        resizer.removeEventListener("pointercancel", onUp);
        try { resizer.releasePointerCapture(e.pointerId); } catch {}
        try { localStorage.setItem("almond_term_h", String(lastH)); } catch {}
        this.#fitTerminal();
      };
      resizer.addEventListener("pointermove", onMove);
      resizer.addEventListener("pointerup", onUp);
      resizer.addEventListener("pointercancel", onUp);
    });
  }

  async #toggleTerminal(force) {
    const dock = $("#terminal-dock");
    const btn = $("#btn-toggle-terminal");
    if (!dock) return;
    const next = typeof force === "boolean" ? force : !this.#termOpen;
    this.#termOpen = next;
    dock.classList.toggle("hidden", !next);
    btn?.classList.toggle("active", next);
    if (!next) return;
    this.#ensureTerminalWidget();
    requestAnimationFrame(async () => {
      this.#fitTerminal(false);
      if (!this.#termId) {
        await this.#startTermSession(false);
      } else {
        this.#fitTerminal(true);
      }
      this.#term?.focus();
    });
  }

  #ensureTerminalWidget() {
    if (this.#term) return;
    const mount = $("#term-mount");
    if (!mount || typeof window.Terminal !== "function") {
      this.#setTermStatus("xterm.js unavailable");
      return;
    }
    const term = new window.Terminal({
      cursorBlink: true,
      fontSize: 13,
      fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
      theme: this.#termTheme(this.#store.get("theme")),
      scrollback: 5000,
    });
    const fitAddon = window.FitAddon ? new window.FitAddon.FitAddon() : null;
    if (fitAddon) term.loadAddon(fitAddon);
    term.open(mount);

    term.attachCustomKeyEventHandler((ev) => {
      if (ev.type !== "keydown") return true;
      if ((ev.ctrlKey || ev.metaKey) && !ev.shiftKey && !ev.altKey && (ev.key === "`" || ev.code === "Backquote")) {
        return false; // Let global handler toggle the terminal panel.
      }
      if ((ev.ctrlKey || ev.metaKey) && ev.shiftKey && ev.key.toLowerCase() === "c") {
        const sel = term.getSelection();
        if (sel) navigator.clipboard?.writeText(sel).catch(() => {});
        return false;
      }
      if ((ev.ctrlKey || ev.metaKey) && ev.shiftKey && ev.key.toLowerCase() === "v") {
        navigator.clipboard?.readText().then((txt) => { if (txt) this.#sendTermInput(txt); }).catch(() => {});
        return false;
      }
      return true;
    });

    term.onData((data) => this.#sendTermInput(data));
    term.onResize(({ cols, rows }) => {
      if (this.#termId) {
        api.post("/api/term/resize", { id: this.#termId, cols, rows }).catch(() => {});
      }
    });

    this.#term = term;
    this.#termFit = fitAddon;
    if (typeof ResizeObserver === "function") {
      this.#termResizeObs = new ResizeObserver(() => {
        if (!this.#termOpen) return;
        clearTimeout(this.#termResizeTimer);
        this.#termResizeTimer = setTimeout(() => this.#fitTerminal(true), 40);
      });
      this.#termResizeObs.observe(mount);
    }
  }

  #fitTerminal(notify = true) {
    if (!this.#term || !this.#termFit || !this.#termOpen) return;
    try {
      this.#termFit.fit();
      if (notify && this.#termId) {
        api.post("/api/term/resize", { id: this.#termId, cols: this.#term.cols, rows: this.#term.rows }).catch(() => {});
      }
    } catch {}
  }

  async #startTermSession(restart = false) {
    if (!this.#term) return;
    const cols = this.#term.cols || 100;
    const rows = this.#term.rows || 24;
    const cwd = this.#store.get("server")?.cwd || "";
    try {
      if (restart) this.#term.reset();
      const r = await api.post("/api/term/start", { cols, rows, cwd, restart });
      if (!r?.ok) {
        this.#setTermStatus(r?.error || "error");
        this.#term.writeln(`\x1b[31m${r?.error || "Failed to start terminal"}\x1b[0m`);
        return;
      }
      this.#termId = r.id;
      const shName = (r.shell || "").split("/").pop() || "shell";
      this.#setTermStatus(`${shName} · ${r.cwd || ""}`);
      this.#fitTerminal(true);
      this.#term.focus();
    } catch (err) {
      this.#setTermStatus(err.message);
    }
  }

  #sendTermInput(data) {
    if (!this.#termId || !data) return;
    this.#termInputQueue.push(data);
    this.#flushTermInput();
  }

  async #flushTermInput() {
    if (this.#termSending || !this.#termInputQueue.length) return;
    this.#termSending = true;
    try {
      while (this.#termInputQueue.length && this.#termId) {
        const chunk = this.#termInputQueue.join("");
        this.#termInputQueue = [];
        await api.post("/api/term/input", { id: this.#termId, data: chunk });
      }
    } catch {
      this.#termInputQueue = [];
    } finally {
      this.#termSending = false;
    }
  }

  #cdTermToWorkspace() {
    const cwd = this.#store.get("server")?.cwd;
    if (!cwd) return;
    const quoted = `'${String(cwd).replace(/'/g, "'\\''")}'`;
    if (!this.#termId) {
      this.#startTermSession(true);
      return;
    }
    this.#sendTermInput(`cd ${quoted}\r`);
    this.#setTermStatus(`cwd · ${cwd}`);
    this.#term?.focus();
  }

  #toggleSidebar() {
    const next = !this.#store.get("sidebarOpen");
    this.#store.set({ sidebarOpen: next }, "layout");
    $("#app").classList.toggle("no-sidebar", !next);
    this.#savePrefs({ sidebar_open: next });
  }

  #toggleInspector() {
    const next = !this.#store.get("inspectorOpen");
    this.#store.set({ inspectorOpen: next }, "layout");
    $("#app").classList.toggle("no-inspector", !next);
    $("#app").classList.toggle("force-inspector", next);
    $("#btn-toggle-inspector").classList.toggle("active", next);
    this.#syncMetricsPolling();
    if (next) this.#openInspector(this.#store.get("inspectorTab"), true);
    else this.#savePrefs({ inspector_open: false });
  }

  #openInspector(tab, persist = true) {
    this.#store.set({ inspectorOpen: true, inspectorTab: tab }, "layout");
    $("#app").classList.remove("no-inspector");
    $("#app").classList.add("force-inspector");
    $("#btn-toggle-inspector").classList.add("active");
    $$(".insp-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    this.#syncMetricsPolling();
    if (tab === "monitor") this.#pollMetrics();
    else if (tab === "diff") { this.#loadDiff(); this.#loadHistory(); }
    else if (tab === "git") this.#loadGit();
    else if (tab === "artifacts") this.#loadArtifacts();
    else if (tab === "tasks") this.#loadDocs();
    this.#renderInspector();
    if (persist) this.#savePrefs({ inspector_open: true, inspector_tab: tab });
  }

  #syncMetricsPolling() {
    const active = this.#store.get("inspectorOpen") && this.#store.get("inspectorTab") === "monitor";
    if (active && !this.#metricsTimer) {
      this.#pollMetrics();
      this.#metricsTimer = setInterval(() => this.#pollMetrics(), 1200);
    } else if (!active && this.#metricsTimer) {
      clearInterval(this.#metricsTimer);
      this.#metricsTimer = null;
    }
  }

  async #pollMetrics() {
    try {
      const data = await api.get("/api/metrics");
      if (data?.metrics) this.#store.pushMetricSample(data.metrics);
      this.#store.set({ metrics: data }, "metrics");
    } catch (e) {
      this.#store.set({ metrics: { metrics: null, error: e.message } }, "metrics");
    }
  }

  async #loadDiff() {
    try {
      const diff = await api.get("/api/diff");
      this.#store.set({ diff }, "change");
      this.#renderInspector();
    } catch {}
  }

  async #loadGit() {
    try {
      const git = await api.get("/api/git/status");
      this.#store.set({ git }, "change");
      this.#renderInspector();
    } catch {}
  }

  async #loadArtifacts() {
    try {
      const artifacts = await api.get("/api/artifacts");
      this.#store.set({ artifacts }, "change");
      this.#renderInspector();
    } catch {}
  }

  async #openArtifactViewer(rawPath, keepView = false) {
    try {
      const data = await api.get(`/api/artifact/text?path=${encodeURIComponent(rawPath)}`);
      const prev = keepView ? this.#store.get("viewer") : null;
      const defaultMode = ["html", "svg", "image", "markdown", "pdf"].includes(data.kind) ? "preview" : "source";
      const viewer = {
        ...data,
        mode: prev?.mode || defaultMode,
        viewport: prev?.viewport || "desktop",
        zoom: this.#getSavedArtifactZoom(),
        cacheBust: Date.now(),
      };
      this.#store.set({ viewer }, "change");
      this.#applyArtifactMaximize(this.#isArtifactMaximized());
      $("#artifact-modal").classList.remove("hidden");
      this.#renderArtifactViewer();
    } catch (err) {
      this.#toast(err.message, "err");
    }
  }

  #getSavedArtifactZoom() {
    const steps = [50, 60, 70, 75, 80, 90, 100, 110, 125, 150, 175, 200];
    try {
      const n = Number(localStorage.getItem("almond_art_zoom"));
      if (steps.includes(n)) return n;
    } catch {}
    return 100;
  }

  #setArtifactZoom(zoom) {
    const v = this.#store.get("viewer");
    if (!v) return;
    const clamped = Math.max(50, Math.min(200, Math.round(zoom)));
    try { localStorage.setItem("almond_art_zoom", String(clamped)); } catch {}
    this.#store.set({ viewer: { ...v, zoom: clamped } }, "change");
    this.#applyArtifactZoom(clamped);
  }

  #stepArtifactZoom(dir) {
    const steps = [50, 60, 70, 75, 80, 90, 100, 110, 125, 150, 175, 200];
    const v = this.#store.get("viewer");
    if (!v) return;
    const cur = v.zoom || 100;
    let idx = steps.indexOf(cur);
    if (idx < 0) {
      idx = steps.findIndex((s) => s >= cur);
      if (idx < 0) idx = steps.length - 1;
    }
    const nextIdx = Math.max(0, Math.min(steps.length - 1, idx + dir));
    this.#setArtifactZoom(steps[nextIdx]);
  }

  #applyArtifactZoom(zoom) {
    const v = this.#store.get("viewer");
    const z = (zoom || 100) / 100;
    const valBtn = $("#art-controls [data-art-zoom='reset']");
    if (valBtn) valBtn.textContent = `${zoom}%`;

    const body = $("#art-body");
    if (!body) return;
    const fr = body.querySelector(".art-iframe");
    const slot = body.querySelector(".art-zoom-slot");
    if (fr && slot) {
      const vp = v?.viewport || "desktop";
      if (vp === "desktop") {
        slot.style.width = "100%";
        slot.style.height = "100%";
        fr.style.width = z === 1 ? "100%" : `${100 / z}%`;
        fr.style.height = z === 1 ? "100%" : `${100 / z}%`;
        fr.style.transform = z === 1 ? "" : `scale(${z})`;
        fr.style.transformOrigin = "top left";
      } else {
        const baseW = vp === "tablet" ? 768 : 390;
        slot.style.width = `${Math.round(baseW * z)}px`;
        slot.style.height = "100%";
        fr.style.width = `${baseW}px`;
        fr.style.height = z === 1 ? "100%" : `${100 / z}%`;
        fr.style.transform = z === 1 ? "" : `scale(${z})`;
        fr.style.transformOrigin = "top left";
      }
      return;
    }
    const code = body.querySelector(".art-code-view");
    if (code) code.style.zoom = z === 1 ? "" : `${zoom}%`;
    const md = body.querySelector(".art-md-view");
    if (md) md.style.zoom = z === 1 ? "" : `${zoom}%`;
    const img = body.querySelector(".art-img-stage img");
    if (img) {
      const fit = v?.fit !== undefined ? Boolean(v.fit) : this.#isArtifactFit();
      img.style.zoom = z === 1 ? "" : `${zoom}%`;
      img.style.maxWidth = (!fit || z > 1) ? "none" : "";
      img.style.maxHeight = (!fit || z > 1) ? "none" : "";
    }
  }

  #isArtifactFit() {
    try { return localStorage.getItem("almond_art_fit") !== "0"; } catch { return true; }
  }

  #setArtifactFit(on) {
    try { localStorage.setItem("almond_art_fit", on ? "1" : "0"); } catch {}
    const v = this.#store.get("viewer");
    if (!v) return;
    this.#store.set({ viewer: { ...v, fit: Boolean(on) } }, "change");
    this.#renderArtifactViewer();
  }

  #isArtifactMaximized() {
    try { return localStorage.getItem("almond_art_max") === "1"; } catch { return false; }
  }

  #applyArtifactMaximize(maxed) {
    const m = $("#artifact-modal .artifact-modal");
    const btn = $("#btn-art-maximize");
    if (m) {
      m.classList.toggle("maximized", maxed);
      if (maxed) {
        m.style.width = "";
        m.style.height = "";
      } else {
        this.#applySavedArtifactSize();
      }
    }
    if (btn) {
      btn.setAttribute("aria-pressed", maxed ? "true" : "false");
      btn.title = t(maxed ? "art_restore" : "art_maximize");
      btn.querySelector(".ico-max")?.classList.toggle("hidden", maxed);
      btn.querySelector(".ico-min")?.classList.toggle("hidden", !maxed);
    }
  }

  #clampArtifactSize(w, h) {
    const maxW = Math.max(480, Math.floor(window.innerWidth * 0.98));
    const maxH = Math.max(320, Math.floor(window.innerHeight * 0.96));
    return {
      w: Math.max(480, Math.min(maxW, Math.round(w))),
      h: Math.max(320, Math.min(maxH, Math.round(h))),
    };
  }

  #applySavedArtifactSize() {
    const m = $("#artifact-modal .artifact-modal");
    if (!m || m.classList.contains("maximized")) return;
    try {
      const raw = localStorage.getItem("almond_art_size");
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (Number.isFinite(parsed?.w) && Number.isFinite(parsed?.h)) {
        const { w, h } = this.#clampArtifactSize(parsed.w, parsed.h);
        m.classList.add("custom-size");
        m.style.width = `${w}px`;
        m.style.height = `${h}px`;
      }
    } catch {}
  }

  #initArtifactResize() {
    const modal = $("#artifact-modal .artifact-modal");
    if (!modal) return;
    $$("[data-art-resize]", modal).forEach((handle) => {
      handle.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 || modal.classList.contains("maximized")) return;
        e.preventDefault();
        e.stopPropagation();
        const dir = handle.dataset.artResize;
        const rect = modal.getBoundingClientRect();
        const startX = e.clientX;
        const startY = e.clientY;
        const startW = rect.width;
        const startH = rect.height;
        let lastSize = { w: startW, h: startH };
        modal.classList.add("resizing", "custom-size");
        try { handle.setPointerCapture(e.pointerId); } catch {}

        const onMove = (ev) => {
          const dx = ev.clientX - startX;
          const dy = ev.clientY - startY;
          // Modal is flex-centered, so each pixel of edge drag changes total size by 2px.
          let nextW = startW;
          let nextH = startH;
          if (dir.includes("e")) nextW = startW + dx * 2;
          if (dir.includes("w")) nextW = startW - dx * 2;
          if (dir.includes("s")) nextH = startH + dy * 2;
          if (dir.includes("n")) nextH = startH - dy * 2;
          lastSize = this.#clampArtifactSize(nextW, nextH);
          modal.style.width = `${lastSize.w}px`;
          modal.style.height = `${lastSize.h}px`;
        };
        const onUp = () => {
          modal.classList.remove("resizing");
          handle.removeEventListener("pointermove", onMove);
          handle.removeEventListener("pointerup", onUp);
          handle.removeEventListener("pointercancel", onUp);
          try { handle.releasePointerCapture(e.pointerId); } catch {}
          try { localStorage.setItem("almond_art_size", JSON.stringify(lastSize)); } catch {}
        };
        handle.addEventListener("pointermove", onMove);
        handle.addEventListener("pointerup", onUp);
        handle.addEventListener("pointercancel", onUp);
      });
    });
  }

  #toggleArtifactMaximize() {
    const next = !$("#artifact-modal .artifact-modal")?.classList.contains("maximized");
    try { localStorage.setItem("almond_art_max", next ? "1" : "0"); } catch {}
    this.#applyArtifactMaximize(next);
  }

  #renderArtifactViewer() {
    const v = this.#store.get("viewer");
    if (!v) return;
    $("#art-title").textContent = v.name || v.path;
    const artSub = $("#art-sub");
    artSub.textContent = `${v.rel || v.path} · ${fmtBytes(v.size)}`;
    artSub.title = v.path || v.rel || "";

    const controls = [];
    if (["html", "svg", "markdown"].includes(v.kind)) {
      controls.push(
        `<button class="btn sm ${v.mode === "preview" ? "primary" : ""}" data-art-mode="preview">${escapeHtml(t("art_preview"))}</button>`,
        `<button class="btn sm ${v.mode === "source" ? "primary" : ""}" data-art-mode="source">${escapeHtml(t("art_source"))}</button>`,
      );
    }
    if (v.kind === "html" && v.mode === "preview") {
      controls.push(
        `<button class="btn sm ${v.viewport === "desktop" ? "primary" : ""}" data-art-vp="desktop">${escapeHtml(t("art_desktop"))}</button>`,
        `<button class="btn sm ${v.viewport === "tablet" ? "primary" : ""}" data-art-vp="tablet">${escapeHtml(t("art_tablet"))}</button>`,
        `<button class="btn sm ${v.viewport === "mobile" ? "primary" : ""}" data-art-vp="mobile">${escapeHtml(t("art_mobile"))}</button>`,
      );
    }
    if (v.kind !== "pdf") {
      const z = v.zoom || 100;
      const fitOn = v.fit !== undefined ? Boolean(v.fit) : this.#isArtifactFit();
      controls.push(
        `<div class="art-zoom-group">` +
        `<button class="btn sm art-zoom-btn" data-art-zoom="out" title="${escapeHtml(t("art_zoom_out"))}">−</button>` +
        `<button class="btn sm art-zoom-val" data-art-zoom="reset" title="${escapeHtml(t("art_zoom_reset"))}">${z}%</button>` +
        `<button class="btn sm art-zoom-btn" data-art-zoom="in" title="${escapeHtml(t("art_zoom_in"))}">+</button>` +
        `</div>`,
      );
      if (v.kind !== "html" || v.mode === "source") {
        controls.push(
          `<button class="btn sm ${fitOn ? "primary" : ""}" data-art-act="toggle-fit" aria-pressed="${fitOn ? "true" : "false"}" title="${escapeHtml(t("art_fit_title"))}">${escapeHtml(t("art_fit"))}</button>`,
        );
      }
    }
    if (v.text != null) {
      controls.push(`<button class="btn sm" data-art-act="copy">${escapeHtml(t("act_copy"))}</button>`);
    }
    controls.push(
      `<button class="btn sm" data-art-act="attach">${escapeHtml(t("art_attach"))}</button>`,
      `<button class="btn sm" data-art-act="refresh">${escapeHtml(t("art_refresh"))}</button>`,
      `<button class="btn sm" data-art-act="open-ext">${escapeHtml(t("art_open_ext"))}</button>`,
      `<button class="btn sm danger" data-art-act="delete">${escapeHtml(t("art_delete"))}</button>`,
    );
    $("#art-controls").innerHTML = controls.join("");

    const body = $("#art-body");
    const tok = encodeURIComponent(getToken());
    const fitOn = v.fit !== undefined ? Boolean(v.fit) : this.#isArtifactFit();
    const fitCls = fitOn ? " is-fit" : "";
    if (v.mode === "source" || v.kind === "code" || v.kind === "text") {
      body.innerHTML = `<pre class="art-code-view${fitCls}"><code>${escapeHtml(v.text ?? "")}</code></pre>`;
    } else if (v.kind === "html") {
      const vpCls = `vp-${v.viewport || "desktop"}`;
      if (v.in_cwd) {
        const encRel = v.rel.split("/").map(encodeURIComponent).join("/");
        body.innerHTML =
          `<div class="art-iframe-wrap">` +
          `<div class="art-zoom-slot"><iframe class="art-iframe ${vpCls}" sandbox="allow-scripts" src="/api/workspace/${tok}/${encRel}?v=${v.cacheBust}"></iframe></div>` +
          `</div>`;
      } else {
        body.innerHTML = `<div class="art-iframe-wrap"><div class="art-zoom-slot"><iframe class="art-iframe ${vpCls}" sandbox="allow-scripts" id="art-srcdoc-frame"></iframe></div></div>`;
        const fr = $("#art-srcdoc-frame");
        if (fr) fr.srcdoc = v.text || "";
      }
    } else if (v.kind === "image" || v.kind === "svg") {
      body.innerHTML = `<div class="art-img-stage${fitCls}"><img alt="${escapeHtml(v.name)}" src="/api/artifact/raw?path=${encodeURIComponent(v.path)}&token=${tok}&v=${v.cacheBust}"></div>`;
    } else if (v.kind === "markdown") {
      body.innerHTML = `<div class="art-md-view md${fitCls}">${renderMarkdown(v.text || "")}</div>`;
    } else if (v.kind === "pdf") {
      body.innerHTML = `<iframe class="art-pdf" src="/api/artifact/raw?path=${encodeURIComponent(v.path)}&token=${tok}&v=${v.cacheBust}"></iframe>`;
    } else {
      body.innerHTML = `<pre class="art-code-view${fitCls}"><code>${escapeHtml(v.text ?? "")}</code></pre>`;
    }
    this.#applyArtifactZoom(v.zoom || 100);
  }

  async #handleArtifactControl(e) {
    const v = this.#store.get("viewer");
    if (!v) return;
    const zoomBtn = e.target.closest("[data-art-zoom]");
    if (zoomBtn) {
      const zAct = zoomBtn.dataset.artZoom;
      if (zAct === "in") this.#stepArtifactZoom(1);
      else if (zAct === "out") this.#stepArtifactZoom(-1);
      else if (zAct === "reset") this.#setArtifactZoom(100);
      return;
    }
    const modeBtn = e.target.closest("[data-art-mode]");
    if (modeBtn) {
      this.#store.set({ viewer: { ...v, mode: modeBtn.dataset.artMode } }, "change");
      this.#renderArtifactViewer();
      return;
    }
    const vpBtn = e.target.closest("[data-art-vp]");
    if (vpBtn) {
      this.#store.set({ viewer: { ...v, viewport: vpBtn.dataset.artVp } }, "change");
      this.#renderArtifactViewer();
      return;
    }
    const actBtn = e.target.closest("[data-art-act]");
    if (!actBtn) return;
    const act = actBtn.dataset.artAct;
    if (act === "toggle-fit") {
      const curFit = v.fit !== undefined ? Boolean(v.fit) : this.#isArtifactFit();
      this.#setArtifactFit(!curFit);
      return;
    }
    if (act === "refresh") {
      await this.#openArtifactViewer(v.path, true);
    } else if (act === "copy" && v.text != null) {
      try {
        await navigator.clipboard.writeText(v.text);
        this.#toast(t("toast_copied_msg"), "ok");
      } catch {}
    } else if (act === "open-ext") {
      try {
        await api.post("/api/artifact/open-external", { path: v.path });
        this.#toast(t("art_opened_ext"), "ok");
      } catch (err) {
        this.#toast(err.message, "err");
      }
    } else if (act === "attach") {
      await this.#attachArtifactRef(
        v.path,
        v.name || v.path,
        v.kind || "text",
        v.size || 0,
        this.#store.get("server")?.name || "",
      );
    } else if (act === "delete") {
      await this.#deleteArtifact(v.path, v.name || v.path);
    }
  }

  #hideArtifactContextMenu() {
    $("#art-ctx-menu")?.classList.add("hidden");
  }

  #initArtifactContextMenu() {
    const menu = $("#art-ctx-menu");
    if (!menu) return;
    document.addEventListener("contextmenu", (e) => {
      const target = e.target.closest("[data-preview-path]");
      if (!target) {
        this.#hideArtifactContextMenu();
        return;
      }
      e.preventDefault();
      e.stopPropagation();
      const rawPath = target.dataset.previewPath || "";
      const name = rawPath.split(/[\\/]/).pop() || rawPath;
      menu.innerHTML =
        `<button type="button" class="ctx-menu-item" role="menuitem" data-ctx-act="preview">👁 ${escapeHtml(t("tool_preview"))}</button>` +
        `<button type="button" class="ctx-menu-item" role="menuitem" data-ctx-act="copy-ref">📋 ${escapeHtml(t("art_copy_ref"))}</button>` +
        `<button type="button" class="ctx-menu-item" role="menuitem" data-ctx-act="attach">📎 ${escapeHtml(t("art_attach"))}</button>`;
      menu.dataset.path = rawPath;
      menu.dataset.name = name;
      menu.classList.remove("hidden");
      const mw = menu.offsetWidth || 210;
      const mh = menu.offsetHeight || 110;
      const x = Math.max(6, Math.min(window.innerWidth - mw - 6, e.clientX));
      const y = Math.max(6, Math.min(window.innerHeight - mh - 6, e.clientY));
      menu.style.left = `${x}px`;
      menu.style.top = `${y}px`;
    });
    menu.addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-ctx-act]");
      if (!btn) return;
      const act = btn.dataset.ctxAct;
      const rawPath = menu.dataset.path || "";
      const name = menu.dataset.name || rawPath;
      this.#hideArtifactContextMenu();
      if (!rawPath) return;
      if (act === "preview") {
        await this.#openArtifactViewer(rawPath);
      } else if (act === "copy-ref") {
        const ref = `\`${rawPath}\``;
        try {
          await navigator.clipboard.writeText(ref);
          this.#toast(t("art_ref_copied"), "ok");
        } catch (err) {
          this.#toast(err.message, "err");
        }
      } else if (act === "attach") {
        const ext = (name.includes(".") ? name.split(".").pop() : "").toLowerCase();
        const isImg = ["png", "jpg", "jpeg", "webp", "gif", "bmp", "ico"].includes(ext);
        await this.#attachArtifactRef(
          rawPath,
          name,
          isImg ? "image" : "text",
          0,
          this.#store.get("server")?.name || "",
        );
      }
    });
    document.addEventListener("click", (e) => {
      if (!menu.classList.contains("hidden") && !e.target.closest("#art-ctx-menu")) {
        this.#hideArtifactContextMenu();
      }
    });
    window.addEventListener("blur", () => this.#hideArtifactContextMenu());
    window.addEventListener("resize", () => this.#hideArtifactContextMenu());
    $("#chat-scroll")?.addEventListener("scroll", () => this.#hideArtifactContextMenu(), { passive: true });
  }

  async #openRefArtifactModal() {
    const modal = $("#ref-artifact-modal");
    const list = $("#ref-art-list");
    if (!modal || !list) return;
    modal.classList.remove("hidden");
    const inp = $("#ref-art-search");
    if (inp) { inp.value = ""; inp.focus(); }
    list.innerHTML = `<div class="dim" style="font-size:12px"><span class="spinner" style="display:inline-block;width:12px;height:12px;vertical-align:-2px"></span> …</div>`;
    try {
      const r = await api.get("/api/artifacts/all");
      this.#refArtifacts = r.items || [];
      this.#renderRefArtifacts();
    } catch (err) {
      list.innerHTML = `<div class="dim" style="font-size:12px">${escapeHtml(err.message)}</div>`;
    }
  }

  #renderRefArtifacts() {
    const list = $("#ref-art-list");
    if (!list) return;
    const q = ($("#ref-art-search")?.value || "").trim().toLowerCase();
    const tok = encodeURIComponent(getToken());
    const items = (this.#refArtifacts || []).filter((it) => {
      if (!q) return true;
      return (
        it.name.toLowerCase().includes(q) ||
        it.rel.toLowerCase().includes(q) ||
        (it.source_chat || "").toLowerCase().includes(q) ||
        (it.source_model || "").toLowerCase().includes(q)
      );
    });
    if (!items.length) {
      list.innerHTML = `<div class="dim" style="font-size:12px">${escapeHtml(t("art_ref_none"))}</div>`;
      return;
    }
    list.innerHTML = items.map((it) => {
      const isImg = it.kind === "image" || it.kind === "svg";
      const thumb = isImg
        ? `<div class="art-thumb"><img loading="lazy" alt="" src="/api/artifact/raw?path=${encodeURIComponent(it.path)}&token=${tok}"></div>`
        : `<div class="art-thumb"><span class="art-kind-badge k-${it.kind}">${escapeHtml((it.ext || it.kind).replace(".", "").toUpperCase().slice(0, 4))}</span></div>`;
      return (
        `<div class="art-item-row">` +
        `<button type="button" class="art-item" data-ref-preview="${escapeHtml(it.path)}" title="${escapeHtml(it.path)}">` +
        `${thumb}` +
        `<div class="art-meta">` +
        `<div class="row-gap" style="gap:6px;flex-wrap:wrap"><span class="art-name">${escapeHtml(it.name)}</span>` +
        `<span class="ref-art-src" title="${escapeHtml(it.source_chat || "")}">${escapeHtml(it.source_chat || "")}</span></div>` +
        `<div class="art-sub">${escapeHtml(it.rel)} · ${fmtBytes(it.size)}</div>` +
        `</div></button>` +
        `<button type="button" class="btn sm primary" data-ref-attach="${escapeHtml(it.path)}" data-ref-name="${escapeHtml(it.name)}" data-ref-kind="${escapeHtml(it.kind)}" data-ref-size="${it.size}" data-ref-src="${escapeHtml(it.source_chat || "")}">${escapeHtml(t("art_attach"))}</button>` +
        `</div>`
      );
    }).join("");
  }

  async #handleRefArtifactClick(e) {
    const prev = e.target.closest("[data-ref-preview]");
    if (prev) {
      await this.#openArtifactViewer(prev.dataset.refPreview);
      return;
    }
    const btn = e.target.closest("[data-ref-attach]");
    if (!btn) return;
    const ok = await this.#attachArtifactRef(
      btn.dataset.refAttach,
      btn.dataset.refName,
      btn.dataset.refKind,
      Number(btn.dataset.refSize) || 0,
      btn.dataset.refSrc || "",
    );
    if (ok) {
      $("#ref-artifact-modal")?.classList.add("hidden");
      $("#composer-input")?.focus();
    }
  }

  async #attachArtifactRef(rawPath, name, kind, size, sourceChat = "") {
    if (!rawPath) return false;
    const srcChat = sourceChat || this.#store.get("server")?.name || "";
    const cur = [...this.#store.get("attachments")];
    const tok = encodeURIComponent(getToken());
    const agentOn = Boolean(this.#store.get("server")?.agent);
    try {
      if (kind === "image") {
        const resp = await fetch(`/api/artifact/raw?path=${encodeURIComponent(rawPath)}&token=${tok}`);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const blob = await resp.blob();
        const dataUrl = await new Promise((res, rej) => {
          const r = new FileReader();
          r.onload = () => res(r.result);
          r.onerror = () => rej(new Error("read failed"));
          r.readAsDataURL(blob);
        });
        cur.push({ kind: "image", name: name || "image.png", dataUrl });
        this.#store.set({ attachments: cur }, "attachments");
        this.#toast(t("art_ref_attached", { name: name || rawPath }), "ok");
        return true;
      }
      if (agentOn || size > 200000) {
        const fromNote = srcChat ? ` from session "${srcChat}"` : "";
        const sizeNote = size > 0 ? ` (${fmtBytes(size)})` : "";
        const refText = `[Reference artifact${fromNote}: \`${rawPath}\`${sizeNote} — read or inspect this file directly if needed.]`;
        cur.push({ kind: "file", name: name || rawPath, path: rawPath, text: refText, chars: refText.length, is_ref: true });
        this.#store.set({ attachments: cur }, "attachments");
        this.#toast(t("art_ref_attached", { name: name || rawPath }), "ok");
        return true;
      }
      const out = await api.post("/api/attachments/read", { path: rawPath });
      cur.push({ kind: "file", name: out.name || name || rawPath, path: rawPath, text: out.text, chars: out.chars });
      this.#store.set({ attachments: cur }, "attachments");
      this.#toast(t("art_ref_attached", { name: out.name || name || rawPath }), "ok");
      return true;
    } catch (err) {
      this.#toast(err.message, "err");
      return false;
    }
  }

  async #deleteArtifact(rawPath, name) {
    if (!rawPath) return;
    if (!confirm(t("art_del_confirm", { name: name || rawPath }))) return;
    try {
      const r = await api.post("/api/artifact/delete", { path: rawPath });
      const msgKey = r.trashed ? "art_deleted_trash" : "art_deleted";
      this.#toast(t(msgKey, { name: name || rawPath }), "ok");
      const cur = this.#store.get("viewer");
      if (cur && (cur.path === rawPath || cur.path === r.path)) {
        $("#artifact-modal")?.classList.add("hidden");
        this.#store.set({ viewer: null }, "change");
      }
      await this.#loadArtifacts();
    } catch (err) {
      this.#toast(err.message, "err");
    }
  }

  async #loadHistory(q = "") {
    try {
      const history = await api.get(`/api/history${q ? `?q=${encodeURIComponent(q)}` : ""}`);
      this.#store.set({ history }, "change");
      this.#renderInspector();
    } catch {}
  }

  async #loadDocs() {
    try {
      const docs = await api.get("/api/docs");
      this.#store.set({ docs }, "change");
      this.#renderInspector();
    } catch {}
  }

  async #refreshSessions() {
    try {
      const r = await api.get("/api/sessions");
      this.#store.set({ sessions: r.sessions || [] }, "sessions");
    } catch {}
  }

  #renderConn() {
    const st = this.#store.get("conn");
    const info = this.#store.get("server")?.server_info;
    const dot = $("#conn-dot");
    const lbl = $("#conn-label");
    const hostEl = $("#conn-host");
    if (st !== "connected") {
      dot.className = `dot ${st === "connecting" ? "warn" : "err"}`;
      lbl.textContent = st === "connecting" ? t("conn_connecting") : t("conn_reconnecting");
    } else if (info && info.reachable === false) {
      dot.className = "dot warn";
      lbl.textContent = t("conn_server_down");
    } else {
      dot.className = "dot ok";
      lbl.textContent = t("conn_connected");
    }
    if (hostEl) {
      hostEl.textContent = info?.host ? `${info.host}:${info.port}` : "";
    }
  }

  #buildServerPreview() {
    const rawUrl = ($("#srv-url-input")?.value || "").trim();
    const rawPort = ($("#srv-port-input")?.value || "").trim();
    if (!rawUrl) return "";
    let full = rawUrl.includes("://") ? rawUrl : `http://${rawUrl}`;
    try {
      const u = new URL(full);
      const scheme = (u.protocol || "http:").replace(":", "");
      if (rawPort) u.port = rawPort;
      else if (!u.port) u.port = scheme === "https" ? "443" : "8150";
      const path = (u.pathname || "").replace(/\/+$/, "").replace(/\/v1$/, "");
      return `${u.protocol}//${u.host}${path}`;
    } catch {
      return rawPort ? `${full}:${rawPort}` : full;
    }
  }

  #syncServerUrlPreview(autoSplit = false) {
    const urlInp = $("#srv-url-input");
    const portInp = $("#srv-port-input");
    const prev = $("#srv-url-preview");
    if (autoSplit && urlInp && portInp) {
      const raw = urlInp.value.trim();
      if (raw.includes("://")) {
        try {
          const u = new URL(raw);
          if (u.port) {
            portInp.value = u.port;
            const path = (u.pathname || "").replace(/\/+$/, "");
            urlInp.value = `${u.protocol}//${u.hostname}${path}`;
          }
        } catch {}
      }
    }
    if (prev) prev.textContent = this.#buildServerPreview() || "http://127.0.0.1:8150";
  }

  #srvDefaultModelsDir = "";

  #syncModelsDirHint() {
    const el = $("#srv-modelsdir-path");
    if (!el) return;
    const raw = ($("#srv-modelsdir-input")?.value || "").trim();
    const eff = raw || this.#srvDefaultModelsDir || "";
    el.textContent = eff ? t("srv_models_at", { path: eff }) : "";
    const rst = $("#btn-srv-modelsdir-reset");
    if (rst) rst.disabled = !raw;
  }

  #setServerModeUI(mode) {
    this.#srvMode = ["bundled", "repo", "remote"].includes(mode) ? mode : "repo";
    $$("[data-srv-mode]").forEach((b) => b.classList.toggle("active", b.dataset.srvMode === this.#srvMode));
    const desc = $("#srv-mode-desc");
    if (desc) desc.textContent = t(`srv_mode_desc_${this.#srvMode}`);
    const isRemote = this.#srvMode === "remote";
    $("#srv-url-field")?.classList.toggle("hidden", !isRemote);
    $("#srv-key-field")?.classList.toggle("hidden", !isRemote);
    $("#srv-modelsdir-field")?.classList.toggle("hidden", isRemote);
    $("#srv-autostart-row")?.classList.toggle("hidden", isRemote);
    $("#srv-runtime-checks")?.classList.toggle("hidden", isRemote);
    if (!isRemote && $("#srv-url-input")) {
      $("#srv-url-input").value = "http://127.0.0.1";
    }
    this.#syncServerUrlPreview(false);
  }

  #renderRuntimeChecks(checks) {
    const el = $("#srv-runtime-checks");
    if (!el) return;
    if (!checks) { el.innerHTML = ""; return; }
    const rows = [
      ["local/router.json", Boolean(checks.router_json)],
      ["almond-engine", Boolean(checks.engine)],
      ["models/", Boolean(checks.models_dir)],
    ];
    if (this.#srvMode === "repo") rows.push(["launch.py", Boolean(checks.launch_py)]);
    el.innerHTML = rows.map(([lbl, ok]) =>
      `<span class="srv-chk ${ok ? "ok" : ""}">${ok ? "✓" : "○"} ${escapeHtml(lbl)}</span>`
    ).join("");
  }

  #setSettingsTab(tab = "appearance") {
    const active = tab === "server" ? "server" : "appearance";
    $$("#settings-tabs [data-settings-tab]").forEach((b) => {
      b.classList.toggle("active", b.dataset.settingsTab === active);
    });
    $("#settings-pane-appearance")?.classList.toggle("hidden", active !== "appearance");
    $("#settings-pane-server")?.classList.toggle("hidden", active !== "server");
    $("#settings-foot-appearance")?.classList.toggle("hidden", active !== "appearance");
    $("#settings-foot-server")?.classList.toggle("hidden", active !== "server");
  }

  async #openSettingsModal(tab = "appearance") {
    const modal = $("#settings-modal");
    if (!modal) return;
    this.#setSettingsTab(tab);
    this.#srvClearKey = false;
    let info = this.#store.get("server")?.server_info;
    try {
      info = await api.get("/api/server");
    } catch {}
    const urlInp = $("#srv-url-input");
    const portInp = $("#srv-port-input");
    const keyInp = $("#srv-key-input");
    const keySaved = $("#srv-key-saved");
    const keyClear = $("#btn-srv-key-clear");
    const keyToggle = $("#btn-srv-key-toggle");
    const dataDirInp = $("#srv-datadir-input");
    const chatsPath = $("#srv-chats-path");
    const box = $("#srv-status-box");
    const srcNote = $("#srv-source-note");

    if (info) {
      const scheme = info.scheme || "http";
      const host = info.host || "127.0.0.1";
      const hostFmt = host.includes(":") ? `[${host}]` : host;
      const bp = info.base_path || "";
      urlInp.value = `${scheme}://${hostFmt}${bp}`;
      portInp.value = String(info.port || (scheme === "https" ? 443 : 8150));
      keySaved.textContent = info.has_api_key ? t("srv_key_saved") : "";
      keyInp.placeholder = info.has_api_key ? t("srv_key_ph_saved") : t("srv_key_ph");
      keyClear.classList.toggle("hidden", !info.has_api_key);
      if (dataDirInp) dataDirInp.value = info.data_dir_override || info.data_dir || "";
      if (chatsPath) chatsPath.textContent = info.chats_dir ? t("srv_chats_at", { path: info.chats_dir }) : "";
      const modelsDirInp = $("#srv-modelsdir-input");
      this.#srvDefaultModelsDir = info.default_models_dir || "";
      if (modelsDirInp) modelsDirInp.value = info.models_dir_override || info.models_dir || "";
      this.#syncModelsDirHint();
      this.#srvAutoStart = info.auto_start_router !== false;
      const asBtn = $("#btn-srv-autostart");
      if (asBtn) {
        asBtn.classList.toggle("on", this.#srvAutoStart);
        asBtn.setAttribute("aria-pressed", this.#srvAutoStart ? "true" : "false");
      }
      this.#setServerModeUI(info.server_mode || (info.is_remote ? "remote" : (info.is_frozen ? "bundled" : "repo")));
      this.#renderRuntimeChecks(info.runtime_checks);
      const srcKey = `srv_source_${info.source || "default"}`;
      srcNote.textContent = t(srcKey);
    } else {
      urlInp.value = "http://127.0.0.1";
      portInp.value = "8150";
      keySaved.textContent = "";
      keyInp.placeholder = t("srv_key_ph");
      keyClear.classList.add("hidden");
      if (dataDirInp) dataDirInp.value = "";
      if (chatsPath) chatsPath.textContent = "";
      srcNote.textContent = "";
    }
    keyInp.value = "";
    keyInp.type = "password";
    if (keyToggle) keyToggle.textContent = t("srv_key_show");
    box.className = "srv-status-box hidden";
    box.textContent = "";
    this.#syncServerUrlPreview(false);
    modal.classList.remove("hidden");
    urlInp.focus();
  }

  async #testServerSettings() {
    const box = $("#srv-status-box");
    const btn = $("#btn-srv-test");
    const url = ($("#srv-url-input")?.value || "").trim();
    const port = ($("#srv-port-input")?.value || "").trim();
    const api_key = $("#srv-key-input")?.value || "";
    box.className = "srv-status-box";
    box.textContent = t("srv_testing");
    btn.disabled = true;
    try {
      const r = await api.post("/api/server/test", {
        url,
        port,
        api_key: api_key || undefined,
        use_saved_key: !this.#srvClearKey,
      });
      if (r.ok) {
        const ver = r.version ? ` · v${r.version}` : "";
        const routed = r.routed ? " · router" : "";
        box.className = "srv-status-box ok";
        box.textContent = t("srv_test_ok", { url: r.url, ms: r.latency_ms, ver, routed });
      } else {
        box.className = "srv-status-box err";
        box.textContent = t("srv_test_err", { err: r.error || "unreachable" });
      }
    } catch (err) {
      box.className = "srv-status-box err";
      box.textContent = t("srv_test_err", { err: err.message });
    } finally {
      btn.disabled = false;
    }
  }

  async #saveServerSettings() {
    const box = $("#srv-status-box");
    const btn = $("#btn-srv-save");
    const url = this.#srvMode === "remote" ? ($("#srv-url-input")?.value || "").trim() : "http://127.0.0.1";
    const port = ($("#srv-port-input")?.value || "").trim();
    const api_key = $("#srv-key-input")?.value || "";
    const curDataDir = ($("#srv-datadir-input")?.value || "").trim();
    const curModelsDir = ($("#srv-modelsdir-input")?.value || "").trim();
    const curInfo = this.#store.get("server")?.server_info;
    const payload = {
      url,
      port,
      api_key: api_key || undefined,
      clear_api_key: this.#srvClearKey,
      server_mode: this.#srvMode,
      models_dir: curModelsDir,
      auto_start_router: this.#srvAutoStart,
      save: true,
    };
    if (curDataDir !== (curInfo?.data_dir_override || curInfo?.data_dir || "")) {
      payload.data_dir = curDataDir;
    }
    btn.disabled = true;
    try {
      const r = await api.post("/api/server", payload);
      this.#srvClearKey = false;
      if (r.state) {
        this.#store.set({ server: r.state }, "state");
      }
      if (r.reachable) {
        this.#toast(t("srv_saved_ok", { url: r.server?.url || url }), "ok");
        $("#settings-modal").classList.add("hidden");
      } else {
        box.className = "srv-status-box err";
        box.textContent = t("srv_saved_offline", { url: r.server?.url || url, err: r.error || "offline" });
        this.#toast(t("srv_saved_offline", { url: r.server?.url || url, err: r.error || "offline" }), "err");
      }
    } catch (err) {
      box.className = "srv-status-box err";
      box.textContent = t("srv_test_err", { err: err.message });
    } finally {
      btn.disabled = false;
    }
  }

  async #resetServerSettings() {
    const btn = $("#btn-srv-reset");
    btn.disabled = true;
    try {
      const r = await api.post("/api/server", { reset: true, save: true });
      this.#srvClearKey = false;
      if (r.state) this.#store.set({ server: r.state }, "state");
      await this.#openSettingsModal();
    } catch (err) {
      this.#toast(err.message, "err");
    } finally {
      btn.disabled = false;
    }
  }

  #renderTopbar() {
    const sv = this.#store.get("server");
    if (!sv) return;

    const ms = $("#model-select");
    const models = sv.models || [];
    const placeholder = !sv.model
      ? `<option value="" selected disabled>${escapeHtml(t("select_model"))}</option>`
      : "";
    const optHtml = placeholder + models.map((m) =>
      `<option value="${escapeHtml(m.id)}" ${m.id === sv.model ? "selected" : ""}>` +
      `${m.status === "loaded" ? "● " : ""}${escapeHtml(m.id)}${m.images ? " 👁" : ""}` +
      `</option>`
    ).join("");
    if (ms.innerHTML !== optHtml) ms.innerHTML = optHtml || `<option>${escapeHtml(sv.model || t("no_models"))}</option>`;
    ms.value = sv.model || "";

    const ts = $("#think-select");
    const lvls = sv.model_info?.levels || [];
    const thHtml = `<option value="">${escapeHtml(t("think_default", { level: sv.model_info?.default_level || "auto" }))}</option>` +
      lvls.map((l) => `<option value="${escapeHtml(l.value)}" ${l.value === sv.level ? "selected" : ""}>${escapeHtml(l.value)}</option>`).join("");
    if (ts.innerHTML !== thHtml) ts.innerHTML = thHtml;
    ts.value = sv.level || "";

    $$("[data-pill]").forEach((btn) => {
      const k = btn.dataset.pill;
      const needsAgent = k !== "agent" && !sv.agent;
      const on = k === "orch"
        ? Boolean(sv.agent && sv.orch?.active)
        : k === "agent"
          ? Boolean(sv.agent)
          : Boolean(sv.agent && sv[k]);
      btn.classList.toggle("on", on);
      btn.classList.toggle("needs-agent", needsAgent);
      if (k === "orch" && sv.orch?.phase) {
        btn.textContent = `${t("mode_orch")}: ${sv.orch.phase}`;
      } else if (k === "orch") {
        btn.textContent = t("mode_orch");
      }
    });

    this.#renderCtxPill();
  }

  #renderCtxPill() {
    const sv = this.#store.get("server");
    if (!sv) return;
    const maxCtx = sv.max_context || 0;
    const used = sv.ctx_used || 0;
    const pct = maxCtx ? Math.min(100, (used / maxCtx) * 100) : 0;
    const fill = $("#ctx-bar-fill");
    if (fill) fill.style.width = `${pct.toFixed(1)}%`;
    const pctTxt = maxCtx ? ` · ${Math.round(pct)}%` : "";
    const label = $("#ctx-label");
    if (label) label.textContent = `${fmtTok(used)} / ${fmtTok(maxCtx)}${pctTxt}`;
  }

  #renderSidebarFooter() {
    const sv = this.#store.get("server");
    const cwdLabel = $("#cwd-label");
    const cwdBtn = $("#btn-pick-cwd");
    if (sv?.cwd) {
      if (cwdLabel) cwdLabel.textContent = sv.cwd;
      if (cwdBtn) cwdBtn.title = `${sv.cwd}\n${t("pick_cwd")}`;
    } else if (cwdBtn) {
      cwdBtn.title = t("pick_cwd");
    }
    const vb = $("#version-badge");
    if (vb) {
      vb.textContent = sv?.version ? `v${sv.version}` : "";
      vb.title = sv?.version_full ? `Almond v${sv.version_full}` : "";
    }
    const av = $("#about-version");
    if (av) {
      av.textContent = sv?.version ? `v${sv.version}` : "";
      av.title = sv?.version_full ? `Almond v${sv.version_full}` : "";
    }
  }

  #renderLoadBanner() {
    const lp = this.#store.get("loadProgress");
    const el = $("#load-banner");
    if (!lp) {
      el.classList.add("hidden");
      return;
    }
    el.classList.remove("hidden");
    const elapsed = Math.round(lp.elapsed);
    if (lp.error) {
      $("#load-banner-text").textContent = lp.model === "router"
        ? t("failed_router", { err: lp.error })
        : t("failed_model", { model: lp.model, err: lp.error });
    } else if (lp.model === "router") {
      $("#load-banner-text").textContent = t("starting_router", { s: elapsed });
    } else {
      const ph = lp.phase ? ` · ${lp.phase}` : "";
      $("#load-banner-text").textContent = t("loading_model", { model: lp.model, phase: ph, s: elapsed });
    }
  }

  #formatSessionTitle(raw) {
    const s = String(raw || "").trim();
    if (!s) return "";
    // Display only: strip auto-generated YYYYMMDD-HHMM- (or -HHMMSS-) prefix and humanize hyphens.
    const m = s.match(/^\d{8}-\d{4}(?:\d{2})?-(.+)$/);
    if (!m) return s;
    return m[1].replace(/[-_]+/g, " ").trim() || s;
  }

  #renderSessions() {
    const q = ($("#session-search").value || "").trim().toLowerCase();
    const bgList = (this.#store.get("server")?.bg_chats || []).filter(
      (b) => !b.name && (!q || (b.title || "").toLowerCase().includes(q) || (b.model || "").toLowerCase().includes(q))
    );
    const list = (this.#store.get("sessions") || []).filter(
      (s) => !q
        || s.name.toLowerCase().includes(q)
        || this.#formatSessionTitle(s.name).toLowerCase().includes(q)
        || (s.model || "").toLowerCase().includes(q)
    );
    const el = $("#session-list");
    if (!bgList.length && !list.length) {
      el.innerHTML = `<div class="dim" style="padding:16px 10px;font-size:12px;text-align:center">${escapeHtml(q ? t("no_matches") : t("no_saved_chats"))}</div>`;
      return;
    }
    const badgeHtml = (it) => {
      if (it.has_gate) return `<span class="session-badge-live gate" title="${escapeHtml(t("bg_chat_gate"))}">!</span>`;
      if (it.busy) return `<span class="session-badge-live" title="${escapeHtml(t("bg_chat_running"))}"></span>`;
      if (it.done_unread) return `<span class="session-badge-live done" title="${escapeHtml(t("bg_chat_done", { title: this.#formatSessionTitle(it.title || it.name || "") }))}"></span>`;
      return "";
    };
    const bgHtml = bgList.map((b) =>
      `<div class="session-item" data-bg-ctx="${escapeHtml(b.ctx_id)}">` +
      `<div class="session-item-title">${badgeHtml(b)}<span class="title-txt">${escapeHtml(b.title || t("new_chat_untitled"))}</span></div>` +
      `<div class="session-item-meta"><span>${escapeHtml(b.model || "?")}</span><span>· ${b.turns || 0}t</span>` +
      `${b.busy ? `<span>· ${escapeHtml(t("bg_chat_running"))}</span>` : ""}</div></div>`
    ).join("");
    const savedHtml = list.map((s) => {
      const displayTitle = this.#formatSessionTitle(s.name);
      const lockIco = s.locked
        ? `<span class="session-lock-ico" title="${escapeHtml(t("lock_locked_tip"))}" aria-label="locked">🔒</span>`
        : "";
      const children = Array.isArray(s.children) ? s.children : [];
      const childrenHtml = children.length
        ? `<div class="session-children">` + children.map((ch) => {
            const stKey = `sub_status_${ch.status || "completed"}`;
            const stLabel = t(stKey) === stKey ? (ch.status || "") : t(stKey);
            const dot = ch.busy ? `<span class="session-badge-live" title="${escapeHtml(stLabel)}"></span>` : "";
            return (
              `<div class="session-child ${ch.active ? "active" : ""}" data-sub-parent="${escapeHtml(s.name)}" data-sub-id="${escapeHtml(ch.id)}">` +
              `<div class="session-child-title">${dot}<span class="title-txt" title="${escapeHtml(ch.title || ch.id)}">${escapeHtml(ch.title || ch.id)}</span></div>` +
              `<div class="session-child-meta"><span>${escapeHtml(stLabel)}</span>${ch.turns ? `<span>· ${ch.turns}m</span>` : ""}</div>` +
              `</div>`
            );
          }).join("") + `</div>`
        : "";
      return (
        `<div class="session-item ${s.active ? "active" : ""}" data-sess-name="${escapeHtml(s.name)}">` +
        `<div class="session-item-title">${!s.active ? badgeHtml(s) : ""}${lockIco}<span class="title-txt" title="${escapeHtml(s.name)}">${escapeHtml(displayTitle)}</span></div>` +
        `<div class="session-item-meta"><span>${escapeHtml(s.model || "?")}</span><span>· ${s.turns}t</span><span>· ${fmtRelTime(s.mtime)}</span></div>` +
        `<div class="session-actions">` +
        `<button type="button" class="lock ${s.locked ? "is-locked" : ""}" data-sess-act="lock" title="${escapeHtml(t("lock_chat_tip"))}">${s.locked ? "🔒" : "🔓"}</button>` +
        `<button type="button" data-sess-act="rename" title="${escapeHtml(t("rename"))}">✎</button>` +
        `<button type="button" class="del" data-sess-act="delete" title="${escapeHtml(t("delete_to_trash"))}">×</button>` +
        `</div></div>` +
        childrenHtml
      );
    }).join("");
    el.innerHTML = bgHtml + savedHtml;
  }

  #openUnlockModal(pending) {
    this.#pendingUnlock = pending;
    const sub = $("#unlock-chat-sub");
    const err = $("#unlock-chat-err");
    const inp = $("#unlock-chat-pw");
    sub.textContent = t(pending.kind === "delete" ? "lock_unlock_delete_sub" : "lock_unlock_sub", {
      name: pending.title || pending.name,
    });
    err.classList.add("hidden");
    err.textContent = "";
    inp.value = "";
    $("#unlock-chat-modal").classList.remove("hidden");
    requestAnimationFrame(() => inp.focus());
  }

  async #submitUnlockModal() {
    const p = this.#pendingUnlock;
    if (!p) return;
    const inp = $("#unlock-chat-pw");
    const errEl = $("#unlock-chat-err");
    const pw = inp.value;
    if (!pw) {
      errEl.textContent = t("lock_err_empty");
      errEl.classList.remove("hidden");
      return;
    }
    errEl.classList.add("hidden");
    try {
      if (p.kind === "switch-ctx") {
        this.#store.set({ todoDockExpanded: false, todoDockDismissedSig: "", autoScroll: true }, "notices");
        await api.post("/api/sessions/switch-ctx", { ctx_id: p.ctxId, password: pw });
        this.#scrollToBottomDeferred();
      } else if (p.kind === "delete") {
        await api.post("/api/sessions/delete", { name: p.name, password: pw });
        this.#deleteDraft(`s:${p.name}`);
      } else if (p.kind === "open-sub") {
        this.#store.set({ autoScroll: true }, "scroll-internal");
        await api.post("/api/sessions/open-sub", { parent: p.name, sub_id: p.subId, password: pw });
        this.#scrollToBottomDeferred();
      } else {
        this.#store.set({ notices: [], todoDockExpanded: false, todoDockDismissedSig: "", autoScroll: true }, "notices");
        await api.post("/api/sessions/load", { name: p.name, background: true, password: pw });
        this.#scrollToBottomDeferred();
      }
      $("#unlock-chat-modal").classList.add("hidden");
      this.#pendingUnlock = null;
      await this.#refreshSessions();
    } catch (err) {
      errEl.textContent = err.status === 403 ? t("lock_err_wrong") : err.message;
      errEl.classList.remove("hidden");
      inp.select();
    }
  }

  #openChatLockModal(sess) {
    this.#lockModalTarget = {
      name: sess.name,
      title: this.#formatSessionTitle(sess.name),
      locked: Boolean(sess.locked),
      active: Boolean(sess.active),
      unlocked: Boolean(sess.unlocked),
    };
    const isLocked = this.#lockModalTarget.locked;
    $("#chat-lock-sub").textContent = t(isLocked ? "lock_manage_sub_edit" : "lock_manage_sub_set", {
      name: this.#lockModalTarget.title,
    });
    $("#chat-lock-cur-wrap").classList.toggle("hidden", !isLocked);
    $("#btn-chat-lock-remove").classList.toggle("hidden", !isLocked);
    $("#btn-chat-lock-now").classList.toggle("hidden", !(isLocked && (this.#lockModalTarget.active || this.#lockModalTarget.unlocked)));
    $("#btn-chat-lock-save").textContent = t(isLocked ? "lock_change_btn" : "lock_set_btn");
    $("#chat-lock-cur").value = "";
    $("#chat-lock-new").value = "";
    $("#chat-lock-confirm").value = "";
    const errEl = $("#chat-lock-err");
    errEl.classList.add("hidden");
    errEl.textContent = "";
    $("#chat-lock-modal").classList.remove("hidden");
    requestAnimationFrame(() => $(isLocked ? "#chat-lock-cur" : "#chat-lock-new").focus());
  }

  async #submitChatLock(action) {
    const tgt = this.#lockModalTarget;
    if (!tgt) return;
    const errEl = $("#chat-lock-err");
    errEl.classList.add("hidden");
    const curPw = $("#chat-lock-cur").value;
    const newPw = $("#chat-lock-new").value;
    const confirmPw = $("#chat-lock-confirm").value;

    const payload = { name: tgt.name, action };
    if (action === "set") {
      if (!newPw) {
        errEl.textContent = t("lock_err_empty");
        errEl.classList.remove("hidden");
        return;
      }
      if (newPw !== confirmPw) {
        errEl.textContent = t("lock_err_mismatch");
        errEl.classList.remove("hidden");
        return;
      }
      if (tgt.locked && !curPw) {
        errEl.textContent = t("lock_err_wrong");
        errEl.classList.remove("hidden");
        return;
      }
      payload.password = newPw;
      payload.current_password = curPw;
    } else if (action === "remove") {
      if (!curPw) {
        errEl.textContent = t("lock_err_wrong");
        errEl.classList.remove("hidden");
        return;
      }
      payload.current_password = curPw;
    }

    try {
      await api.post("/api/sessions/lock", payload);
      $("#chat-lock-modal").classList.add("hidden");
      this.#lockModalTarget = null;
      await this.#refreshSessions();
      if (action === "set") this.#toast(t("toast_lock_set"), "ok");
      else if (action === "remove") this.#toast(t("toast_lock_removed"), "ok");
      else if (action === "lock") this.#toast(t("toast_lock_closed"), "ok");
    } catch (err) {
      errEl.textContent = err.status === 403 ? t("lock_err_wrong") : err.message;
      errEl.classList.remove("hidden");
    }
  }

  #formatStreamToolNote(rawName, bytes = 0) {
    const name = String(rawName || "").trim();
    const keyMap = {
      write_file: "wt_write_file",
      edit_file: "wt_edit_file",
      edit_files: "wt_edit_file",
      apply_patch: "wt_patch",
      read_file: "wt_read_file",
      read_document: "wt_read_doc",
      list_dir: "wt_list_dir",
      run_command: "wt_command",
      todo_write: "wt_todo",
      ask_user: "wt_ask",
      grep: "wt_search",
      glob: "wt_find_files",
      search_docs: "wt_search_docs",
      symbols: "wt_symbols",
      git: "wt_git",
      memory: "wt_memory",
      recall: "wt_recall",
      view_image: "wt_image",
      web_search: "wt_web_search",
      web_fetch: "wt_web_fetch",
      job_output: "wt_job",
      job_stop: "wt_job",
      schedule: "wt_schedule",
      schedule_stop: "wt_schedule",
      hand_back: "wt_hand_back",
    };
    const key = keyMap[name] || (name.startsWith("gui_") ? "wt_gui" : "");
    const kb = bytes >= 1024 ? (bytes / 1024).toFixed(1) : "";
    if (key) {
      const label = t(key);
      return kb ? `${label} (${kb} KB)…` : `${label}…`;
    }
    const fallback = name || "tool";
    return kb ? t("writing_tool_kb", { name: fallback, kb }) : t("writing_tool", { name: fallback });
  }

  #scheduleStreamRender() {
    if (this.#rafPending) return;
    this.#rafPending = true;
    requestAnimationFrame(() => {
      this.#rafPending = false;
      this.#renderStream();
    });
  }

  #msgOpts() {
    const sv = this.#store.get("server");
    return {
      showThinking: sv?.show_thinking ?? !(sv?.agent),
      verbose: sv?.verbose ?? false,
      hasTts: sv?.has_tts ?? false,
      allowSavedAsk: !(sv?.busy) && !(this.#store.get("pendingGates") || []).length,
    };
  }

  #liveToolsSig(liveTools) {
    if (!liveTools?.length) return "";
    return JSON.stringify(liveTools.map((x) => [x.id, x.name, x.label, x.detail, x.done, x.is_error, x.open, x.elapsed, (x.output || "").length]));
  }

  #renderWelcome() {
    const el = $("#chat-welcome");
    if (!el) return;
    const msgs = this.#store.get("messages") || [];
    const stream = this.#store.get("stream");
    const liveTools = this.#store.get("liveTools") || [];
    const gates = this.#store.get("pendingGates") || [];
    const notices = this.#store.get("notices") || [];
    if (msgs.length || stream || liveTools.length || gates.length || notices.length) {
      if (el.innerHTML) el.innerHTML = "";
      return;
    }
    el.innerHTML =
      `<div class="welcome">` +
      `<svg class="welcome-logo" viewBox="0 0 128 128"><rect x="6" y="6" width="116" height="116" rx="28" fill="#1b1f29" stroke="#2e3545" stroke-width="4"/><path d="M64 24 C82 40, 96 62, 92 84 C88 99, 76 106, 64 106 C52 106, 40 99, 36 84 C32 62, 46 40, 64 24 Z" fill="#e5a158"/><path d="M64 36 C60 52, 60 76, 64 98" stroke="#6e3c11" stroke-opacity="0.45" stroke-width="4" fill="none" stroke-linecap="round"/></svg>` +
      `<h1>${escapeHtml(t("welcome_title"))}</h1>` +
      `<p>${escapeHtml(t("welcome_sub"))}</p>` +
      `<div class="welcome-grid">` +
      `<button class="welcome-card" data-preset="${escapeHtml(t("preset_explore_prompt"))}"><strong>${escapeHtml(t("preset_explore_title"))}</strong><span>${escapeHtml(t("preset_explore_sub"))}</span></button>` +
      `<button class="welcome-card" data-preset="/plan "><strong>${escapeHtml(t("preset_plan_title"))}</strong><span>${escapeHtml(t("preset_plan_sub"))}</span></button>` +
      `<button class="welcome-card" data-preset-tab="orch"><strong>${escapeHtml(t("preset_orch_title"))}</strong><span>${escapeHtml(t("preset_orch_sub"))}</span></button>` +
      `<button class="welcome-card" data-preset-tab="monitor"><strong>${escapeHtml(t("preset_mon_title"))}</strong><span>${escapeHtml(t("preset_mon_sub"))}</span></button>` +
      `</div></div>`;
  }

  #readDraftsMap() {
    try {
      const raw = localStorage.getItem("almond_drafts_v1");
      const parsed = raw ? JSON.parse(raw) : {};
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch {
      return {};
    }
  }

  #writeDraftsMap(map) {
    try {
      localStorage.setItem("almond_drafts_v1", JSON.stringify(map));
    } catch {}
  }

  #draftKey(sv = this.#store.get("server")) {
    return sv?.name ? `s:${sv.name}` : "__new__";
  }

  #loadDraft(key) {
    if (!key) return "";
    const map = this.#readDraftsMap();
    return typeof map[key] === "string" ? map[key] : "";
  }

  #saveDraft(text, key = this.#activeDraftKey) {
    if (!key) return;
    const map = this.#readDraftsMap();
    if (text && text.length > 0) map[key] = text;
    else delete map[key];
    this.#writeDraftsMap(map);
  }

  #saveCurrentDraft() {
    const ta = $("#composer-input");
    if (!ta || !this.#activeDraftKey) return;
    this.#saveDraft(ta.value, this.#activeDraftKey);
  }

  #deleteDraft(key) {
    if (!key) return;
    const map = this.#readDraftsMap();
    if (key in map) {
      delete map[key];
      this.#writeDraftsMap(map);
    }
  }

  #renameDraft(oldKey, newKey) {
    if (!oldKey || !newKey || oldKey === newKey) return;
    const map = this.#readDraftsMap();
    if (oldKey in map) {
      map[newKey] = map[oldKey];
      delete map[oldKey];
      this.#writeDraftsMap(map);
    }
  }

  #syncDraftForServer(sv) {
    const ta = $("#composer-input");
    if (!ta || !sv) return;
    const nextKey = this.#draftKey(sv);
    if (this.#activeDraftKey === null) {
      this.#activeDraftKey = nextKey;
      const saved = this.#loadDraft(nextKey);
      if (saved && !ta.value) {
        ta.value = saved;
        this.#autoGrow(ta);
      }
      return;
    }
    if (nextKey === this.#activeDraftKey) return;
    // Preserve any follow-up text typed while a newly sent chat receives its saved name.
    if (this.#justSentNew && this.#activeDraftKey === "__new__" && nextKey.startsWith("s:")) {
      this.#justSentNew = false;
      this.#activeDraftKey = nextKey;
      this.#saveDraft(ta.value, nextKey);
      return;
    }
    this.#justSentNew = false;
    this.#saveDraft(ta.value, this.#activeDraftKey);
    this.#activeDraftKey = nextKey;
    ta.value = this.#loadDraft(nextKey);
    this.#autoGrow(ta);
  }

  #renderSubViewBanner() {
    const el = $("#sub-view-banner");
    if (!el) return;
    const sv = this.#store.get("server");
    const subView = sv?.sub_view;
    const activeSub = sv?.active_sub;
    if (subView) {
      const stKey = `sub_status_${subView.status || "completed"}`;
      const stLabel = t(stKey) === stKey ? (subView.status || "") : t(stKey);
      const canResume = !subView.live && !sv?.busy;
      const resumeBtn = canResume
        ? `<button type="button" class="btn sm primary" data-sub-action="resume" data-sub-parent="${escapeHtml(subView.parent || "")}" data-sub-id="${escapeHtml(subView.sub_id || "")}">${escapeHtml(t("sub_view_resume"))}</button>`
        : "";
      el.className = `sub-view-banner${subView.live ? " is-live" : ""}`;
      el.innerHTML =
        `<span>└─ ${escapeHtml(t("sub_view_banner", { title: subView.title || subView.sub_id, status: stLabel }))}</span>` +
        `<span class="row-gap">${resumeBtn}<button type="button" class="btn sm" data-sub-action="back">${escapeHtml(t("sub_view_back"))}</button></span>`;
      return;
    }
    if (activeSub && activeSub.parent && (!sv?.name || activeSub.parent === sv.name)) {
      el.className = "sub-view-banner is-live";
      el.innerHTML =
        `<span>${escapeHtml(t("sub_live_banner", { title: activeSub.title || "Exec", n: activeSub.turns || 0 }))}</span>` +
        `<button type="button" class="btn sm primary" data-sub-action="open-live" data-sub-parent="${escapeHtml(activeSub.parent)}">${escapeHtml(t("sub_live_open"))}</button>`;
      return;
    }
    el.className = "sub-view-banner hidden";
    el.innerHTML = "";
  }

  async #syncArchivedMessages(sv, { forceImages = false } = {}) {
    const count = Number(sv?.compacted_count || 0);
    const sig = String(sv?.compacted_sig || "");
    const cur = this.#store.get("archived");
    if (!count || !sig || sv?.sub_view) {
      if (cur || this.#store.get("archivedLoading")) {
        this.#archivedSeq += 1;
        this.#lastArchivedFetchSig = "";
        this.#store.set({ archived: null, archivedLoading: false, archivedExpanded: true }, "archived");
        this.#renderArchived();
      }
      return;
    }
    if (!forceImages && cur?.sig === sig) return;
    if (!forceImages && this.#store.get("archivedLoading") && this.#lastArchivedFetchSig === sig) return;
    this.#lastArchivedFetchSig = sig;
    const seq = ++this.#archivedSeq;
    const sameChat = Boolean(cur?.sig && cur.sig.split("|")[0] === sig.split("|")[0]);
    this.#store.set({
      archived: sameChat ? cur : null,
      archivedLoading: true,
      archivedExpanded: sameChat ? this.#store.get("archivedExpanded") : true,
    }, "archived");
    this.#renderArchived();
    try {
      const qs = forceImages ? "?images=1" : "";
      const data = await api.get(`/api/chat/archived${qs}`);
      if (seq !== this.#archivedSeq) return;
      this.#store.set({ archived: data, archivedLoading: false }, "archived");
      this.#renderArchived();
    } catch {
      if (seq !== this.#archivedSeq) return;
      this.#lastArchivedFetchSig = "";
      this.#store.set({ archivedLoading: false }, "archived");
      this.#renderArchived();
    }
  }

  #renderArchived() {
    const el = $("#chat-archived");
    if (!el) return;
    const archived = this.#store.get("archived");
    const loading = Boolean(this.#store.get("archivedLoading"));
    const expanded = Boolean(this.#store.get("archivedExpanded"));
    const opts = this.#msgOpts();
    const sc = $("#chat-scroll");
    const autoScroll = Boolean(this.#store.get("autoScroll"));
    const prevH = sc ? sc.scrollHeight : 0;
    const prevTop = sc ? sc.scrollTop : 0;
    el.innerHTML = renderArchivedSection(archived, {
      expanded,
      loading,
      showThinking: opts.showThinking,
      verbose: opts.verbose,
    });
    if (sc) {
      if (autoScroll) {
        requestAnimationFrame(() => this.#scrollToBottom(false));
      } else {
        const delta = sc.scrollHeight - prevH;
        if (delta !== 0) sc.scrollTop = Math.max(0, prevTop + delta);
      }
    }
  }

  #renderMessages() {
    const el = $("#chat-messages");
    if (!el) return;
    const msgs = this.#store.get("messages") || [];
    const opts = this.#msgOpts();
    this.#lastMsgOptsSig = `${opts.showThinking}|${opts.verbose}|${opts.hasTts}|${opts.allowSavedAsk}`;
    el.innerHTML = msgs.length ? renderMessageList(msgs, opts) : "";
    el.querySelectorAll("img").forEach((img) => {
      if (!img.complete) {
        img.addEventListener("load", () => {
          if (this.#store.get("autoScroll")) this.#scrollToBottom(false);
        }, { once: true });
      }
    });
    if (this.#store.get("autoScroll")) {
      requestAnimationFrame(() => this.#scrollToBottom(false));
    }
  }

  #renderStream() {
    const slot = $("#chat-stream");
    if (!slot) return;
    const stream = this.#store.get("stream");
    const liveTools = this.#store.get("liveTools") || [];
    const opts = this.#msgOpts();

    if (!stream && !liveTools.length) {
      const sv = this.#store.get("server");
      const lp = this.#store.get("loadProgress");
      const isLoading = Boolean(lp && !lp.done && !lp.error);
      const busyLabel = sv?.busy ? (sv.busy_label || "thinking") : "";
      if (busyLabel && busyLabel !== "loading" && !isLoading) {
        const existing = $("#busy-banner");
        if (!existing || existing.dataset.busyLabel !== busyLabel) {
          slot.innerHTML = renderBusyBanner(busyLabel, sv?.model || "");
          if (this.#store.get("autoScroll")) this.#scrollToBottom(false);
        }
        return;
      }
      if (slot.innerHTML) slot.innerHTML = "";
      this.#lastStreamReasoning = "";
      this.#lastStreamContent = "";
      this.#lastStreamToolsSig = "";
      this.#renderWelcome();
      return;
    }

    const welcome = $("#chat-welcome");
    if (welcome && welcome.innerHTML) welcome.innerHTML = "";

    const draft = $("#streaming-draft");
    if (!draft) {
      slot.innerHTML = renderStreamingDraft(stream, liveTools, opts);
      this.#lastStreamReasoning = stream?.reasoning || "";
      this.#lastStreamContent = stream?.content || "";
      this.#lastStreamToolsSig = this.#liveToolsSig(liveTools);
      if (this.#store.get("autoScroll")) this.#scrollToBottom(false);
      return;
    }

    // In-place updates: keep #streaming-draft DOM node, CSS animations, spinner, scrollTop, and toggle state intact.
    const modelEl = $("#stream-model");
    if (modelEl) {
      const mText = stream?.model || "assistant";
      if (modelEl.textContent !== mText) modelEl.textContent = mText;
    }
    const phaseEl = $("#stream-phase");
    if (phaseEl) {
      const pText = formatStreamPhase(stream?.orch_phase || "");
      phaseEl.classList.toggle("hidden", !pText);
      if (phaseEl.textContent !== pText) phaseEl.textContent = pText;
    }
    const reasoning = stream?.reasoning || "";
    const content = stream?.content || "";
    const noteEl = $("#stream-tool-note");
    if (noteEl) {
      const nText = stream?.toolNote || (!reasoning && !content && !liveTools.length
        ? (stream?.is_compact ? t("busy_compacting") : t("stream_working"))
        : "");
      noteEl.classList.toggle("hidden", !nText);
      if (noteEl.textContent !== nText) noteEl.textContent = nText;
    }

    if (reasoning !== this.#lastStreamReasoning) {
      this.#lastStreamReasoning = reasoning;
      const box = $("#stream-think-box");
      const lbl = $("#stream-think-label");
      const tc = $("#stream-think-content");
      if (box && lbl && tc) {
        if (reasoning) {
          box.classList.remove("hidden");
          lbl.textContent = t("thinking_stream", { tok: fmtTok(reasoning.length / 4) });
          const atBottom = tc.scrollHeight - tc.scrollTop - tc.clientHeight < 32;
          tc.textContent = reasoning.trimStart();
          if (atBottom) tc.scrollTop = tc.scrollHeight;
        } else {
          box.classList.add("hidden");
          lbl.textContent = "";
          tc.textContent = "";
        }
      }
    }

    if (content !== this.#lastStreamContent) {
      this.#lastStreamContent = content;
      const bodyEl = $("#stream-body");
      if (bodyEl) {
        if (content) {
          bodyEl.classList.remove("hidden");
          bodyEl.innerHTML = renderMarkdown(content);
        } else {
          bodyEl.classList.add("hidden");
          bodyEl.innerHTML = "";
        }
      }
    }

    const toolsSig = this.#liveToolsSig(liveTools);
    if (toolsSig !== this.#lastStreamToolsSig) {
      this.#lastStreamToolsSig = toolsSig;
      const toolsEl = $("#stream-live-tools");
      if (toolsEl) {
        toolsEl.innerHTML = liveTools.map((tItem) => renderToolCard(tItem)).join("");
      }
    }

    if (this.#store.get("autoScroll")) this.#scrollToBottom(false);
  }

  #renderGates() {
    const el = $("#chat-gates");
    if (!el) return;
    const gates = this.#store.get("pendingGates") || [];
    const sig = gates.map((g) => g.gate_id).join(",");
    if (sig === this.#lastGatesSig) return;
    this.#lastGatesSig = sig;
    el.innerHTML = gates.map(renderGateCard).join("");
  }

  #renderNotices() {
    const el = $("#chat-notices");
    if (!el) return;
    const notices = this.#store.get("notices") || [];
    el.innerHTML = notices.map((n, idx) => {
      if (n.kind === "step_limit") {
        const msg = n.can_long
          ? t("notice_step_limit", { steps: n.steps || 50 })
          : t("notice_step_limit_long", { steps: n.steps || 1000 });
        const longBtn = n.can_long
          ? `<button class="btn btn-sm" type="button" data-notice-action="enable-long-continue" data-notice-idx="${idx}">${escapeHtml(t("notice_enable_long_btn"))}</button>`
          : "";
        return (
          `<div class="msg-system-note is-warn">` +
          `<div class="note-text">${escapeHtml(msg)}</div>` +
          `<div class="note-actions">` +
          `<button class="btn btn-sm btn-primary" type="button" data-notice-action="continue" data-notice-idx="${idx}">${escapeHtml(t("notice_continue_btn"))}</button>` +
          longBtn +
          `</div>` +
          `<button class="icon-btn note-close" type="button" data-dismiss-notice="${idx}" title="×">×</button></div>`
        );
      }
      if (n.kind === "goal_limit") {
        const msg = t("notice_goal_limit", { rounds: n.rounds || 20 });
        return (
          `<div class="msg-system-note is-warn">` +
          `<div class="note-text">${escapeHtml(msg)}</div>` +
          `<div class="note-actions">` +
          `<button class="btn btn-sm btn-primary" type="button" data-notice-action="continue" data-notice-idx="${idx}">${escapeHtml(t("notice_continue_btn"))}</button>` +
          `</div>` +
          `<button class="icon-btn note-close" type="button" data-dismiss-notice="${idx}" title="×">×</button></div>`
        );
      }
      return (
        `<div class="msg-system-note">${escapeHtml(n.text)}` +
        `<button class="icon-btn note-close" type="button" data-dismiss-notice="${idx}" title="×">×</button></div>`
      );
    }).join("");
  }

  #renderChat() {
    this.#renderSubViewBanner();
    this.#renderArchived();
    this.#renderMessages();
    this.#renderStream();
    this.#renderGates();
    this.#renderNotices();
    this.#renderWelcome();
    if (this.#store.get("autoScroll")) this.#scrollToBottom(false);
  }

  #renderTasksStrip() {
    const sv = this.#store.get("server");
    const strip = $("#tasks-strip");
    if (!sv) { strip.classList.add("hidden"); return; }
    const rows = [];
    const todos = sv.tasks?.todo || [];
    const todoSt = todoStats(todos);
    const todoSig = this.#todoSig(todos);
    if (todoSt.total > 0 && (!todoSt.allDone || todoSig !== this.#store.get("todoDockDismissedSig"))) {
      const expanded = Boolean(this.#store.get("todoDockExpanded"));
      const ico = todoSt.allDone
        ? `<span class="todo-ico done" aria-hidden="true">✓</span>`
        : todoSt.active
          ? `<span class="todo-ico active" aria-hidden="true"><span class="todo-pulse"></span></span>`
          : `<span class="todo-ico pending" aria-hidden="true">○</span>`;
      const pillCls = todoSt.allDone ? "done" : todoSt.active ? "active" : "";
      const summary = todoSt.active
        ? todoSt.active.content
        : todoSt.allDone
          ? t("todo_all_done")
          : (todoSt.nextPending?.content || "");
      const dismissBtn = todoSt.allDone
        ? `<button class="icon-btn todo-dismiss-btn" type="button" data-strip-act="todo-dismiss" title="${escapeHtml(t("todo_dismiss"))}">×</button>`
        : "";
      const body = expanded
        ? `<div class="todo-dock-body">${renderTodoListItems(todos)}</div>` +
          `<div class="todo-dock-foot">` +
          `<span class="dim">${escapeHtml(t("todo_progress", { done: todoSt.done, total: todoSt.total }))}</span>` +
          `<button class="btn sm" type="button" data-strip-act="todo-clear">${escapeHtml(t("ag_goal_clear"))}</button>` +
          `</div>`
        : "";
      rows.push(
        `<div class="todo-dock ${expanded ? "expanded" : ""} ${todoSt.allDone ? "done" : ""}">` +
        `<div class="todo-dock-head" role="button" tabindex="0" data-strip-act="todo-toggle" title="${escapeHtml(t("todo_expand"))}">` +
        `${ico}` +
        `<span class="todo-pill ${pillCls}">${todoSt.done}/${todoSt.total}</span>` +
        `<span class="todo-dock-summary">${escapeHtml(summary)}</span>` +
        `<span class="todo-mini-bar" aria-hidden="true"><span class="todo-mini-fill ${todoSt.allDone ? "done" : ""}" style="width:${todoSt.pct}%"></span></span>` +
        `<span class="todo-chev" aria-hidden="true">▸</span>` +
        `${dismissBtn}` +
        `</div>${body}</div>`
      );
    }
    for (const j of (sv.tasks?.jobs || []).filter((x) => x.running).slice(0, 2)) {
      rows.push(`<div class="strip-row"><span class="tag job">${escapeHtml(t("strip_job"))} #${j.id}</span><span class="strip-text mono">${escapeHtml(j.cmd)} · ${escapeHtml(j.state)}</span><button class="btn sm danger" data-strip-act="job-stop" data-strip-id="${j.id}">${escapeHtml(t("btn_stop"))}</button></div>`);
    }
    for (const it of (sv.tasks?.schedule || []).slice(0, 2)) {
      rows.push(`<div class="strip-row"><span class="tag sched">${escapeHtml(t("strip_sched"))} #${it.id}</span><span class="strip-text">${escapeHtml(it.when)} · ${escapeHtml(it.prompt)}</span><button class="btn sm danger" data-strip-act="sched-stop" data-strip-id="${it.id}">${escapeHtml(t("btn_stop"))}</button></div>`);
    }
    for (const q of (sv.queue || []).slice(0, 3)) {
      rows.push(
        `<div class="strip-row"><span class="tag queue">${escapeHtml(t("strip_queued"))}</span><span class="strip-text">${escapeHtml(q.text || t("attachments_only"))}</span>` +
        `<button class="btn sm" data-strip-act="q-edit" data-strip-id="${escapeHtml(q.id)}">${escapeHtml(t("btn_edit"))}</button>` +
        `<button class="btn sm purple" data-strip-act="q-now" data-strip-id="${escapeHtml(q.id)}">${escapeHtml(t("btn_now"))}</button>` +
        `<button class="btn sm danger" data-strip-act="q-drop" data-strip-id="${escapeHtml(q.id)}">×</button></div>`
      );
    }
    if (!rows.length) {
      strip.classList.add("hidden");
      strip.innerHTML = "";
    } else {
      strip.classList.remove("hidden");
      strip.innerHTML = rows.join("");
    }
  }

  #renderComposerState() {
    const sv = this.#store.get("server");
    const generating = Boolean(sv?.generating);
    const loading = Boolean(sv?.busy && !generating);
    $("#btn-stop").classList.toggle("hidden", !generating);
    $("#btn-send-now").classList.toggle("hidden", !generating);
    const sendBtn = $("#btn-send");
    sendBtn.disabled = loading;
    const attachBtn = $("#btn-attach");
    if (attachBtn) attachBtn.disabled = loading;
    const micBtn = $("#btn-mic");
    if (micBtn) micBtn.disabled = loading;
    sendBtn.textContent = generating ? t("btn_queue") : t("btn_send");
    $("#composer-hint").textContent = generating ? t("hint_generating") : t("hint_idle");
  }

  #renderAttachments() {
    const atts = this.#store.get("attachments");
    const row = $("#attachments-row");
    if (!atts.length) {
      row.classList.add("hidden");
      row.innerHTML = "";
      return;
    }
    row.classList.remove("hidden");
    row.innerHTML = atts.map((a, i) =>
      `<div class="att-chip">` +
      (a.kind === "image" ? `<img src="${escapeHtml(a.dataUrl)}" alt="">` : `<span>${a.is_ref ? "🔗" : "📄"}</span>`) +
      `<span title="${escapeHtml(a.path || a.name)}">${escapeHtml(a.name)}</span>` +
      `<button type="button" data-att-rm="${i}">×</button>` +
      `</div>`
    ).join("");
  }

  #renderInspector() {
    const body = $("#insp-body");
    const tab = this.#store.get("inspectorTab");
    if (tab === "monitor") body.innerHTML = renderMonitorTab(this.#store);
    else if (tab === "agent") body.innerHTML = renderAgentTab(this.#store);
    else if (tab === "orch") body.innerHTML = renderOrchTab(this.#store);
    else if (tab === "diff") body.innerHTML = renderDiffTab(this.#store);
    else if (tab === "git") body.innerHTML = renderGitTab(this.#store);
    else if (tab === "artifacts") body.innerHTML = renderArtifactsTab(this.#store);
    else if (tab === "tasks") body.innerHTML = renderTasksTab(this.#store);
  }

  async #handleChatClick(e) {
    const dismissNote = e.target.closest("[data-dismiss-notice]");
    if (dismissNote) {
      const idx = Number(dismissNote.dataset.dismissNotice);
      const list = [...(this.#store.get("notices") || [])];
      list.splice(idx, 1);
      this.#store.set({ notices: list }, "notices");
      return;
    }
    const noticeAct = e.target.closest("[data-notice-action]");
    if (noticeAct) {
      const idx = Number(noticeAct.dataset.noticeIdx);
      const list = [...(this.#store.get("notices") || [])];
      if (!Number.isNaN(idx)) list.splice(idx, 1);
      this.#store.set({ notices: list }, "notices");
      const act = noticeAct.dataset.noticeAction;
      if (act === "enable-long-continue") {
        try {
          await api.post("/api/settings", { long_task: true });
        } catch (err) {
          this.#toast(err.message, "err");
          return;
        }
      }
      if (act === "continue" || act === "enable-long-continue") {
        const contWord = t("notice_continue_prompt");
        try {
          await api.post("/api/chat/send", { text: contWord, images: [], attachments: [], send_now: false });
        } catch (err) {
          this.#toast(err.message, "err");
        }
      }
      return;
    }
    const preset = e.target.closest("[data-preset]");
    if (preset) {
      const ta = $("#composer-input");
      ta.value = preset.dataset.preset;
      if (!ta.value.endsWith(" ")) this.#send(false);
      else ta.focus();
      return;
    }
    const presetTab = e.target.closest("[data-preset-tab]");
    if (presetTab) {
      this.#openInspector(presetTab.dataset.presetTab);
      return;
    }

    const img = e.target.closest("[data-action='lightbox']");
    if (img) {
      $("#lightbox-img").src = img.src;
      $("#lightbox-modal").classList.remove("hidden");
      return;
    }

    const copyB64 = e.target.closest("[data-copy-b64]");
    if (copyB64) {
      try {
        const text = decodeURIComponent(escape(atob(copyB64.dataset.copyB64)));
        await navigator.clipboard.writeText(text);
        this.#toast(t("toast_copied_code"), "ok");
      } catch {}
      return;
    }

    const previewEl = e.target.closest("[data-preview-path]");
    if (previewEl) {
      e.preventDefault();
      e.stopPropagation();
      this.#openArtifactViewer(previewEl.dataset.previewPath);
      return;
    }

    const toolHead = e.target.closest("[data-action='toggle-tool']");
    if (toolHead) {
      toolHead.closest(".tool-card").classList.toggle("open");
      return;
    }
    const thinkHead = e.target.closest("[data-action='toggle-think']");
    if (thinkHead) {
      thinkHead.closest(".think-box").classList.toggle("open");
      return;
    }

    const actBtn = e.target.closest("[data-action]");
    if (actBtn) {
      const act = actBtn.dataset.action;
      if (act === "edit-last" || act === "edit-at") {
        const isEarlier = act === "edit-at";
        const idx = isEarlier ? Number(actBtn.dataset.msgIdx) : null;
        if (isEarlier && (!Number.isInteger(idx) || idx < 0)) return;
        const sv = this.#store.get("server");
        if (sv?.busy) {
          this.#toast(t("err_busy_edit"), "err");
          return;
        }
        if (isEarlier && !confirm(t("edit_from_confirm"))) return;
        try {
          const r = await api.post("/api/chat/edit", isEarlier ? { index: idx } : {});
          if (r.ok) {
            const ta = $("#composer-input");
            ta.value = r.text || "";
            this.#autoGrow(ta);
            this.#saveCurrentDraft();
            ta.focus();
            if (r.images?.length) {
              this.#store.set({
                attachments: r.images.map((u, i) => ({ kind: "image", name: `image-${i + 1}.png`, dataUrl: u })),
              }, "attachments");
            }
          }
        } catch (err) {
          this.#toast(err.message, "err");
        }
      } else if (act === "retry-last") {
        const sv = this.#store.get("server");
        if (sv?.routed && (!sv.model || sv.model_mismatch)) {
          this.#openMismatchModal({ kind: "retry" });
          return;
        }
        await api.post("/api/chat/retry");
      } else if (act === "undo-last") {
        await api.post("/api/chat/undo");
      } else if (act === "copy-text") {
        const list = actBtn.dataset.msgScope === "archived"
          ? (this.#store.get("archived")?.messages || [])
          : (this.#store.get("messages") || []);
        const m = list[Number(actBtn.dataset.msgIdx)];
        if (m?.text) {
          await navigator.clipboard.writeText(m.text);
          this.#toast(t("toast_copied_msg"), "ok");
        }
      } else if (act === "copy-code") {
        const list = actBtn.dataset.msgScope === "archived"
          ? (this.#store.get("archived")?.messages || [])
          : (this.#store.get("messages") || []);
        const m = list[Number(actBtn.dataset.msgIdx)];
        const matches = [...(m?.text || "").matchAll(/```[^\n]*\n([\s\S]*?)```/g)];
        if (matches.length) {
          await navigator.clipboard.writeText(matches.at(-1)[1].trimEnd());
          this.#toast(t("toast_copied_code"), "ok");
        }
      } else if (act === "toggle-archived") {
        this.#store.set({ archivedExpanded: !this.#store.get("archivedExpanded") }, "archived");
        this.#renderArchived();
      } else if (act === "load-archived-images") {
        await this.#syncArchivedMessages(this.#store.get("server"), { forceImages: true });
      } else if (act === "speak-msg") {
        const m = this.#store.get("messages")[Number(actBtn.dataset.msgIdx)];
        if (m?.text) this.#playTts(m.text);
      }
      return;
    }

    const gateBtn = e.target.closest("[data-gate-act]");
    if (gateBtn) {
      const gid = gateBtn.dataset.gateId;
      const decision = gateBtn.dataset.gateAct;
      const noteInput = $(`[data-gate-input="${gid}"]`);
      const note = noteInput ? noteInput.value : "";
      await this.#respondGate(gid, { decision, note });
      return;
    }

    const askOpt = e.target.closest("[data-gate-ask-val]");
    if (askOpt) {
      await this.#respondGate(askOpt.dataset.gateId, { answer: askOpt.dataset.gateAskVal });
      return;
    }

    const askSub = e.target.closest("[data-gate-ask-submit]");
    if (askSub) {
      const gid = askSub.dataset.gateAskSubmit;
      const inp = $(`[data-gate-input="${gid}"]`);
      await this.#respondGate(gid, { answer: inp?.value || "" });
      return;
    }

    const savedOpt = e.target.closest("[data-saved-ask-val]");
    if (savedOpt) {
      await this.#sendSavedAskAnswer(savedOpt.dataset.savedAskVal);
      return;
    }

    const savedSub = e.target.closest("[data-saved-ask-submit]");
    if (savedSub) {
      const card = savedSub.closest(".saved-ask-card");
      const inp = card?.querySelector("[data-saved-ask-input]");
      const val = (inp?.value || "").trim();
      if (val) await this.#sendSavedAskAnswer(val);
    }
  }

  async #sendSavedAskAnswer(answer) {
    const text = String(answer || "").trim();
    if (!text) return;
    const ta = $("#composer-input");
    if (ta) {
      ta.value = text;
      this.#autoGrow(ta);
    }
    await this.#send(false);
  }

  async #respondGate(gateId, payload) {
    try {
      await api.post("/api/gate/respond", { gate_id: gateId, ...payload });
    } catch (err) {
      this.#toast(err.message, "err");
    }
  }

  async #handleInspectorClick(e) {
    const sw = e.target.closest("[data-setting-toggle]");
    if (sw) {
      const key = sw.dataset.settingToggle;
      const sv = this.#store.get("server");
      try {
        await api.post("/api/settings", { [key]: !sv[key] });
      } catch (err) {
        this.#toast(err.message, "err");
      }
      return;
    }

    const osw = e.target.closest("[data-orch-toggle]");
    if (osw) {
      const key = osw.dataset.orchToggle;
      const o = this.#store.get("server")?.orch || {};
      try {
        await api.post("/api/orch", { [key]: !o[key] });
      } catch (err) {
        this.#toast(err.message, "err");
      }
      return;
    }

    const jLog = e.target.closest("[data-job-log]");
    if (jLog) {
      const jid = Number(jLog.dataset.jobLog);
      const r = await api.get(`/api/jobs/${jid}/log?lines=120`);
      const logs = new Map(this.#store.get("jobLogs"));
      logs.set(jid, r);
      this.#store.set({ jobLogs: logs }, "change");
      this.#renderInspector();
      return;
    }

    const jStop = e.target.closest("[data-job-stop]");
    if (jStop) {
      await api.post(`/api/jobs/${jStop.dataset.jobStop}/stop`);
      return;
    }

    const sStop = e.target.closest("[data-sched-stop]");
    if (sStop) {
      await api.post("/api/schedule/stop", { target: sStop.dataset.schedStop });
      return;
    }

    const docForget = e.target.closest("[data-doc-forget]");
    if (docForget) {
      await api.post("/api/docs/forget", { path: docForget.dataset.docForget });
      this.#loadDocs();
      return;
    }

    const previewBtn = e.target.closest("[data-preview-path]");
    if (previewBtn) {
      e.stopPropagation();
      await this.#openArtifactViewer(previewBtn.dataset.previewPath);
      return;
    }

    const gitDiffRow = e.target.closest("[data-git-diff-path]");
    if (gitDiffRow) {
      const gpath = gitDiffRow.dataset.gitDiffPath;
      const gscope = gitDiffRow.dataset.gitDiffScope;
      const key = `${gscope}:${gpath}`;
      const curMap = new Map(this.#store.get("gitDiffs"));
      if (curMap.has(key)) {
        curMap.delete(key);
        this.#store.set({ gitDiffs: curMap }, "change");
        this.#renderInspector();
      } else {
        try {
          const data = await api.get(`/api/git/diff?path=${encodeURIComponent(gpath)}&scope=${encodeURIComponent(gscope)}`);
          curMap.set(key, data);
          this.#store.set({ gitDiffs: curMap }, "change");
          this.#renderInspector();
        } catch (err) {
          this.#toast(err.message, "err");
        }
      }
      return;
    }

    const artAttach = e.target.closest("[data-art-attach]");
    if (artAttach) {
      e.stopPropagation();
      await this.#attachArtifactRef(
        artAttach.dataset.artAttach,
        artAttach.dataset.artName,
        artAttach.dataset.artKind,
        Number(artAttach.dataset.artSize) || 0,
        this.#store.get("server")?.chat_name || "",
      );
      return;
    }

    const artDel = e.target.closest("[data-art-del]");
    if (artDel) {
      e.stopPropagation();
      await this.#deleteArtifact(artDel.dataset.artDel, artDel.dataset.artName || artDel.dataset.artDel);
      return;
    }

    const artFilter = e.target.closest("[data-art-filter]");
    if (artFilter) {
      this.#store.set({ artifactFilter: artFilter.dataset.artFilter }, "change");
      this.#renderInspector();
      return;
    }

    const recallBtn = e.target.closest("[data-recall-turn]");
    if (recallBtn) {
      const num = Number(recallBtn.dataset.recallTurn);
      const mode = recallBtn.dataset.recallMode;
      const m = new Map(this.#store.get("historyRecalls"));
      if (m.get(num) === mode) m.delete(num);
      else m.set(num, mode);
      this.#store.set({ historyRecalls: m }, "change");
      this.#renderInspector();
      return;
    }

    const actBtn = e.target.closest("[data-action]");
    if (!actBtn) return;
    const act = actBtn.dataset.action;

    if (act === "forget-cache") {
      try {
        const r = await api.post("/api/chat/forget");
        this.#toast(t("toast_cache_cleared", { pool: r.pool ?? 0, disk: r.disk ?? 0 }), "ok");
      } catch (err) { this.#toast(err.message, "err"); }
    } else if (act === "open-free-gpu") {
      $("#free-gpu-modal").classList.remove("hidden");
    } else if (act === "tools-all") {
      await api.post("/api/settings", { extra_tools: this.#store.get("server")?.extra_tools_available || [] });
    } else if (act === "tools-none") {
      await api.post("/api/settings", { extra_tools: [] });
    } else if (act === "set-goal") {
      const g = $("#goal-input")?.value?.trim() || "";
      await api.post("/api/settings", { goal: g });
      this.#toast(g ? t("toast_goal_set", { goal: g }) : t("toast_goal_cleared"), "ok");
    } else if (act === "clear-goal") {
      await api.post("/api/settings", { goal: "" });
      this.#toast(t("toast_goal_cleared"));
    } else if (act === "allow-dir-pick") {
      const r = await api.post("/api/fs/pick-dir", { title: t("dlg_allow_dir") });
      if (r.path) await api.post("/api/settings", { allow_dir: r.path });
    } else if (act === "clear-allowed-dirs") {
      await api.post("/api/settings", { clear_allowed_dirs: true });
    } else if (act === "load-mcp-pick") {
      const r = await api.post("/api/fs/pick-file", { title: t("dlg_mcp") });
      if (r.path) {
        try {
          await api.post("/api/settings", { mcp_config: r.path });
          this.#toast(t("toast_mcp_loaded"), "ok");
        } catch (err) { this.#toast(err.message, "err"); }
      }
    } else if (act === "orch-save") {
      try {
        const r = await api.post("/api/orch", { save: true });
        this.#toast(t("toast_orch_saved", { path: r.saved || "local/orchestrator.json" }), "ok");
      } catch (err) { this.#toast(err.message, "err"); }
    } else if (act === "refresh-diff") {
      this.#loadDiff();
    } else if (act === "open-revert-modal") {
      const diff = this.#store.get("diff");
      $("#revert-modal-body").innerHTML = (diff?.files || []).map((f) =>
        `<div class="mono" style="font-size:12px">• ${escapeHtml(f.path)} (${escapeHtml(f.status)})</div>`
      ).join("") || `<div class="dim">${escapeHtml(t("revert_none"))}</div>`;
      $("#revert-modal").classList.remove("hidden");
    } else if (act === "compact-now") {
      try {
        await api.post("/api/chat/compact");
        this.#toast(t("toast_compacting"));
      } catch (err) { this.#toast(err.message, "err"); }
    } else if (act === "history-search-go") {
      this.#loadHistory($("#history-search")?.value || "");
    } else if (act === "history-apply-recall") {
      const obj = Object.fromEntries(this.#store.get("historyRecalls").entries());
      await api.post("/api/history/recall", { turns: obj });
      this.#store.set({ historyRecalls: new Map() }, "change");
      this.#toast(t("toast_recalled"), "ok");
      this.#renderInspector();
    } else if (act === "history-drop-recall") {
      await api.post("/api/history/recall", { drop: true });
      this.#store.set({ historyRecalls: new Map() }, "change");
      this.#renderInspector();
    } else if (act === "todo-clear") {
      await api.post("/api/todo/clear");
    } else if (act === "sched-add") {
      const spec = $("#sched-spec")?.value?.trim();
      if (!spec) return;
      try {
        await api.post("/api/schedule/add", { spec });
        $("#sched-spec").value = "";
        this.#toast(t("toast_schedule_added"), "ok");
      } catch (err) { this.#toast(err.message, "err"); }
    } else if (act === "git-refresh") {
      this.#store.set({ gitDiffs: new Map() }, "change");
      this.#loadGit();
    } else if (act === "art-refresh") {
      this.#loadArtifacts();
    } else if (act === "art-from-chats") {
      await this.#openRefArtifactModal();
    } else if (act === "art-pick-file") {
      const r = await api.post("/api/fs/pick-file", { title: t("dlg_open_artifact") });
      if (r.path) await this.#openArtifactViewer(r.path);
    } else if (act === "doc-index-pick") {
      const r = await api.post("/api/fs/pick-dir", { title: t("dlg_index_dir") });
      if (r.path) {
        try {
          await api.post("/api/docs/index", { path: r.path });
          this.#toast(t("toast_indexing", { path: r.path }));
        } catch (err) { this.#toast(err.message, "err"); }
      }
    } else if (act === "doc-drop-pick") {
      const r = await api.post("/api/fs/pick-dir", { title: t("dlg_drop_dir") });
      if (r.path) {
        const res = await api.post("/api/docs/drop", { path: r.path });
        this.#toast(t("toast_dropped_files", { n: res.dropped || 0 }));
        this.#loadDocs();
      }
    } else if (act === "sampling-apply") {
      const sampling = {};
      $$("[data-sampling-key]").forEach((inp) => {
        sampling[inp.dataset.samplingKey] = inp.value === "" ? null : Number(inp.value);
      });
      await api.post("/api/settings", { sampling });
      this.#toast(t("toast_sampling_updated"), "ok");
    } else if (act === "sampling-reset") {
      await api.post("/api/settings", { reset_sampling: true });
      this.#toast(t("toast_sampling_reset"));
    } else if (act === "system-save") {
      await api.post("/api/settings", { system: $("#system-prompt-input")?.value || "" });
      this.#toast(t("toast_system_saved"), "ok");
    }
  }

  async #handleInspectorChange(e) {
    if (e.target.dataset.settingNumber) {
      const key = e.target.dataset.settingNumber;
      let val = e.target.value === "" ? 0 : Math.round(Number(e.target.value));
      if (!Number.isFinite(val)) val = 0;
      val = Math.max(0, Math.min(100, val));
      e.target.value = String(val);
      if (key === "think_lines") {
        this.#lastThinkLines = val;
        this.#applyThinkLines(val);
      }
      try {
        await api.post("/api/settings", { [key]: val });
      } catch (err) {
        this.#toast(err.message, "err");
      }
      return;
    }
    if (e.target.dataset.extraTool) {
      const chosen = $$("[data-extra-tool]:checked").map((x) => x.dataset.extraTool);
      await api.post("/api/settings", { extra_tools: chosen });
      return;
    }
    if (e.target.dataset.orchField) {
      const f = e.target.dataset.orchField;
      const val = f === "max_rounds" ? Number(e.target.value) : e.target.value;
      await api.post("/api/orch", { [f]: val });
    }
  }

  #handleComposerKeydown(e) {
    const slashOpen = !$("#slash-menu").classList.contains("hidden");
    if (slashOpen) {
      const items = this.#menuMode === "mention" ? this.#mentionMatches : this.#slashMatches;
      if (e.key === "Escape") {
        e.preventDefault();
        this.#hideSlashMenu();
        return;
      }
      if (e.key === "ArrowDown" && items.length) {
        e.preventDefault();
        this.#slashActive = (this.#slashActive + 1) % items.length;
        if (this.#menuMode === "mention") this.#renderMentionMenu();
        else this.#renderSlashMenu();
        return;
      }
      if (e.key === "ArrowUp" && items.length) {
        e.preventDefault();
        this.#slashActive = (this.#slashActive - 1 + items.length) % items.length;
        if (this.#menuMode === "mention") this.#renderMentionMenu();
        else this.#renderSlashMenu();
        return;
      }
      if (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey && items.length)) {
        if (this.#menuMode === "mention" && items.length) {
          e.preventDefault();
          const pick = items[this.#slashActive];
          if (pick) this.#pickMention(pick.path);
          return;
        }
        const cur = $("#composer-input").value;
        if (/^\/[^\s]*$/.test(cur)) {
          e.preventDefault();
          const pick = this.#slashMatches[this.#slashActive];
          if (pick) {
            $("#composer-input").value = `/${pick.name} `;
            this.#hideSlashMenu();
          }
          return;
        }
      }
    }

    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      this.#send(true);
    } else if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      this.#send(false);
    } else if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "v") {
      // WebKit2GTK 4.1 on Wayland may skip the `paste` event for image-only clipboards.
      const ta = $("#composer-input");
      const beforeVal = ta.value;
      const beforeStamp = this.#lastPasteAt;
      setTimeout(() => {
        if (this.#lastPasteAt === beforeStamp && ta.value === beforeVal) {
          this.#pasteImageFromBackend();
        }
      }, 80);
    }
  }

  #updateSlashMenu() {
    const ta = $("#composer-input");
    const val = ta.value;
    const m = val.match(/^\/([^\s]*)$/);
    if (m) {
      if (this.#mentionTimer) { clearTimeout(this.#mentionTimer); this.#mentionTimer = null; }
      const q = m[1].toLowerCase();
      const cmds = this.#store.get("server")?.commands || [];
      this.#slashMatches = cmds.filter((c) => c.name.startsWith(q)).slice(0, 12);
      this.#slashActive = 0;
      if (!this.#slashMatches.length) { this.#hideSlashMenu(); return; }
      this.#menuMode = "slash";
      this.#renderSlashMenu();
      return;
    }
    const caret = typeof ta.selectionStart === "number" ? ta.selectionStart : val.length;
    const before = val.slice(0, caret);
    const mm = before.match(/(^|\s)@([^\s]*)$/);
    if (mm) {
      const start = caret - mm[2].length - 1;
      this.#mentionRange = { start, end: caret };
      const q = mm[2];
      if (this.#mentionTimer) clearTimeout(this.#mentionTimer);
      const seq = ++this.#mentionSeq;
      this.#mentionTimer = setTimeout(async () => {
        try {
          const r = await api.get(`/api/files/list?q=${encodeURIComponent(q)}&limit=20`);
          if (seq !== this.#mentionSeq) return;
          this.#mentionMatches = Array.isArray(r?.files) ? r.files : [];
          this.#slashActive = 0;
          this.#menuMode = "mention";
          this.#renderMentionMenu();
        } catch {
          if (seq === this.#mentionSeq) this.#hideSlashMenu();
        }
      }, 80);
      return;
    }
    this.#hideSlashMenu();
  }

  #renderMentionMenu() {
    const menu = $("#slash-menu");
    menu.classList.remove("hidden");
    if (!this.#mentionMatches.length) {
      menu.innerHTML = `<div class="slash-item is-empty"><span>${escapeHtml(t("mention_empty"))}</span></div>`;
      return;
    }
    menu.innerHTML = this.#mentionMatches.map((f, i) => {
      const icon = f.is_image ? "🖼" : "📄";
      const sz = f.size ? fmtBytes(f.size) : "";
      return (
        `<div class="slash-item ${i === this.#slashActive ? "active" : ""}" data-mention-path="${escapeHtml(f.path)}">` +
        `<code>${icon} @${escapeHtml(f.path)}</code>` +
        `<span>${escapeHtml(sz)}</span></div>`
      );
    }).join("");
  }

  async #pickMention(relPath) {
    const ta = $("#composer-input");
    const range = this.#mentionRange;
    this.#hideSlashMenu();
    if (range) {
      const val = ta.value;
      const insert = `@${relPath} `;
      ta.value = val.slice(0, range.start) + insert + val.slice(range.end);
      const pos = range.start + insert.length;
      if (ta.setSelectionRange) ta.setSelectionRange(pos, pos);
      this.#autoGrow(ta);
    }
    ta.focus();
    const cur = this.#store.get("attachments") || [];
    if (cur.some((a) => a.path === relPath || a.name === relPath)) return;
    try {
      const att = await api.post("/api/files/read", { path: relPath });
      if (!att || (!att.text && !att.dataUrl)) return;
      const next = [...(this.#store.get("attachments") || [])];
      if (!next.some((a) => a.path === relPath || a.name === relPath)) {
        next.push(att);
        this.#store.set({ attachments: next }, "attachments");
      }
      if (att.truncated) this.#toast(t("mention_truncated", { path: relPath }), "");
    } catch (err) {
      this.#toast(err.message || t("mention_err"), "err");
    }
  }

  #renderSlashMenu() {
    const menu = $("#slash-menu");
    menu.classList.remove("hidden");
    menu.innerHTML = this.#slashMatches.map((c, i) =>
      `<div class="slash-item ${i === this.#slashActive ? "active" : ""}" data-slash-cmd="${escapeHtml(c.name)}">` +
      `<code>/${escapeHtml(c.name)}${c.args ? " " + escapeHtml(c.args) : ""}</code>` +
      `<span>${escapeHtml(c.desc)}</span></div>`
    ).join("");
  }

  #hideSlashMenu() {
    if (this.#mentionTimer) { clearTimeout(this.#mentionTimer); this.#mentionTimer = null; }
    this.#mentionSeq++;
    this.#menuMode = "";
    this.#mentionRange = null;
    $("#slash-menu").classList.add("hidden");
  }

  static #INSTANT_SLASH = new Set([
    "", "stats", "diff", "clear", "ctx", "tokens", "status", "thinking",
    "cmd", "copy", "queue", "todo", "jobs", "help", "models", "sessions",
    "hide", "show", "verbose", "voice", "say", "quit", "exit", "q", "system",
  ]);

  #parseSlash(text) {
    if (!text.startsWith("/")) return null;
    const sp = text.indexOf(" ");
    const cmd = (sp === -1 ? text.slice(1) : text.slice(1, sp)).trim().toLowerCase();
    const arg = sp === -1 ? "" : text.slice(sp + 1).trim();
    return { cmd, arg };
  }

  #isInstantSlash(text) {
    const p = this.#parseSlash(text);
    if (!p) return false;
    if (AlmondApp.#INSTANT_SLASH.has(p.cmd)) return true;
    if (p.cmd === "history") {
      const first = p.arg.split(/\s+/)[0] || "";
      return p.arg !== "drop" && first !== "add";
    }
    if (p.cmd === "set") return !p.arg;
    return false;
  }

  #isKnownSlash(text) {
    const p = this.#parseSlash(text);
    if (!p) return false;
    if (AlmondApp.#INSTANT_SLASH.has(p.cmd) || p.cmd === "yes") return true;
    const cmds = this.#store.get("server")?.commands || [];
    return cmds.some((c) => c.name === p.cmd);
  }

  async #send(sendNow = false, modelOpts = null) {
    const ta = $("#composer-input");
    const text = ta.value.trim();
    const atts = this.#store.get("attachments");
    const images = atts.filter((a) => a.kind === "image").map((a) => a.dataUrl);
    const files = atts.filter((a) => a.kind === "file").map((a) => ({
      name: a.name,
      text: a.text,
      ...(a.is_ref ? { is_ref: true, path: a.path || "" } : {}),
    }));
    if (!text && !images.length && !files.length) return;

    const sv = this.#store.get("server");
    const isInstant = this.#isInstantSlash(text);
    const hasAtts = images.length > 0 || files.length > 0;
    const isSlash = isInstant || (text.startsWith("/") && (!hasAtts || this.#isKnownSlash(text)));

    if (isInstant) {
      this.#hideSlashMenu();
      ta.value = "";
      this.#autoGrow(ta);
      try {
        await api.post("/api/chat/command", { command: text });
      } catch (err) {
        this.#toast(err.message, "err");
        ta.value = text;
        this.#autoGrow(ta);
      }
      return;
    }

    if (sv?.busy && !sv?.generating) return;
    if (isSlash && text.toLowerCase() === "/retry" && !modelOpts && sv?.routed && (!sv.model || sv.model_mismatch)) {
      this.#hideSlashMenu();
      ta.value = "";
      this.#autoGrow(ta);
      this.#openMismatchModal({ kind: "retry" });
      return;
    }
    if (!modelOpts && !isSlash && sv?.routed && (!sv.model || sv.model_mismatch)) {
      this.#openMismatchModal({ kind: "send", text, images, files, sendNow });
      return;
    }

    if (isSlash && hasAtts) {
      this.#hideSlashMenu();
      ta.value = "";
      this.#autoGrow(ta);
      try {
        await api.post("/api/chat/command", { command: text });
      } catch (err) {
        this.#toast(err.message, "err");
        ta.value = text;
        this.#autoGrow(ta);
      }
      return;
    }

    const sentKey = this.#activeDraftKey;
    const wasNew = sentKey === "__new__";
    this.#hideSlashMenu();
    ta.value = "";
    this.#autoGrow(ta);
    this.#saveDraft("", sentKey);
    if (wasNew) this.#justSentNew = true;
    this.#store.set({ attachments: [], autoScroll: true }, "attachments");

    try {
      await api.post("/api/chat/send", {
        text,
        images,
        attachments: files,
        send_now: sendNow,
        ...(modelOpts || {}),
      });
    } catch (err) {
      this.#justSentNew = false;
      this.#toast(err.message, "err");
      ta.value = text;
      this.#autoGrow(ta);
      this.#saveCurrentDraft();
    }
  }

  #openMismatchModal(action) {
    const sv = this.#store.get("server");
    if (!sv) return;
    this.#pendingMismatchAction = action;
    const saved = sv.chat_saved_model || "";
    const current = sv.model || "";
    const models = sv.models || [];
    const savedAvailable = models.some((m) => m.id === saved);
    const titleEl = $("#model-mismatch-modal .modal-head span");
    const btnSaved = $("#btn-mm-load-saved");
    const btnKeep = $("#btn-mm-keep-current");

    if (!current && saved) {
      if (titleEl) titleEl.textContent = t("mm_no_model_title");
      $("#mm-desc").textContent = t("mm_desc_no_model_saved", { saved });
      btnSaved.textContent = savedAvailable ? t("mm_load_saved", { model: saved }) : t("mm_not_avail", { model: saved });
      btnSaved.disabled = !savedAvailable;
      btnSaved.classList.remove("hidden");
      btnKeep.classList.add("hidden");
    } else if (!current && !saved) {
      if (titleEl) titleEl.textContent = t("mm_no_model_title");
      $("#mm-desc").textContent = t("mm_desc_no_model_new");
      btnSaved.classList.add("hidden");
      btnKeep.classList.add("hidden");
    } else {
      if (titleEl) titleEl.textContent = t("mm_diff_title");
      $("#mm-desc").textContent = t("mm_desc_diff", { saved, current });
      btnSaved.textContent = savedAvailable ? t("mm_load_saved", { model: saved }) : t("mm_not_avail", { model: saved });
      btnSaved.disabled = !savedAvailable;
      btnSaved.classList.toggle("hidden", !saved);
      btnKeep.textContent = t("mm_keep_current", { model: current });
      btnKeep.classList.remove("hidden");
    }

    const sel = $("#mm-other-select");
    sel.innerHTML = models
      .map((m) => `<option value="${escapeHtml(m.id)}" ${m.id === saved ? "selected" : ""}>${escapeHtml(m.id)}${m.status === "loaded" ? " " + escapeHtml(t("active_tag")) : ""}</option>`)
      .join("");
    $("#model-mismatch-modal").classList.remove("hidden");
  }

  async #resolveMismatch(modelOpts) {
    const act = this.#pendingMismatchAction;
    this.#pendingMismatchAction = null;
    $("#model-mismatch-modal").classList.add("hidden");
    if (!act) return;
    this.#store.set({ autoScroll: true }, "scroll-internal");
    if (act.kind === "retry") {
      try {
        await api.post("/api/chat/retry", modelOpts);
        this.#scrollToBottomDeferred();
      } catch (err) {
        this.#toast(err.message, "err");
      }
      return;
    }
    await this.#send(act.sendNow, modelOpts);
    this.#scrollToBottomDeferred();
  }

  async #newChat() {
    try {
      this.#store.set({ notices: [], todoDockExpanded: false, todoDockDismissedSig: "" }, "notices");
      await api.post("/api/chat/new", { background: true });
      this.#refreshSessions();
    } catch (err) {
      this.#toast(err.message, "err");
    }
  }

  async #exportChat() {
    try {
      const r = await api.post("/api/chat/export");
      const blob = new Blob([r.markdown || ""], { type: "text/markdown" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = r.filename || "almond-chat.md";
      a.click();
      URL.revokeObjectURL(a.href);
    } catch (err) {
      this.#toast(err.message, "err");
    }
  }

  async #handlePaste(e) {
    this.#lastPasteAt = Date.now();
    const cd = e.clipboardData;
    const files = [];
    for (const it of cd?.items || []) {
      if (it.kind === "file") {
        const f = it.getAsFile();
        if (f) files.push(f);
      }
    }
    if (!files.length && cd?.files?.length) {
      for (const f of cd.files) files.push(f);
    }
    if (files.length) {
      e.preventDefault();
      await this.#addFiles(files);
      return;
    }
    // WebKit2GTK 4.1 on Linux often omits image items from clipboardData; fall back to OS clipboard.
    const plain = cd?.getData?.("text/plain") || "";
    if (!plain) {
      await this.#pasteImageFromBackend();
    }
  }

  async #pasteImageFromBackend() {
    if (this.#clipBusy) return false;
    this.#clipBusy = true;
    try {
      const r = await api.get("/api/clipboard/image");
      if (r?.ok && r.data_url) {
        const cur = [...this.#store.get("attachments")];
        cur.push({ kind: "image", name: r.name || "clipboard.png", dataUrl: r.data_url });
        this.#store.set({ attachments: cur }, "attachments");
        return true;
      }
    } catch {
      // Clipboard fallback is best-effort; ignore silently when unavailable.
    } finally {
      this.#clipBusy = false;
    }
    return false;
  }

  async #addFiles(fileList) {
    const cur = [...this.#store.get("attachments")];
    for (const f of Array.from(fileList)) {
      if (f.type.startsWith("image/")) {
        const dataUrl = await new Promise((res) => {
          const r = new FileReader();
          r.onload = () => res(r.result);
          r.readAsDataURL(f);
        });
        cur.push({ kind: "image", name: f.name || "image.png", dataUrl });
      } else {
        const b64 = await new Promise((res) => {
          const r = new FileReader();
          r.onload = () => res(String(r.result).split(",")[1] || "");
          r.readAsDataURL(f);
        });
        try {
          const out = await api.post("/api/attachments/read", { name: f.name, data_b64: b64 });
          cur.push({ kind: "file", name: out.name, text: out.text, chars: out.chars });
        } catch (err) {
          this.#toast(t("toast_read_error", { name: f.name, err: err.message }), "err");
        }
      }
    }
    this.#store.set({ attachments: cur }, "attachments");
  }

  async #toggleMic() {
    const btn = $("#btn-mic");
    if (this.#mediaRec && this.#mediaRec.state === "recording") {
      this.#mediaRec.stop();
      btn.classList.remove("active");
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      $("#audio-picker").click();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      this.#recChunks = [];
      this.#mediaRec = new MediaRecorder(stream);
      this.#mediaRec.ondataavailable = (e) => { if (e.data.size) this.#recChunks.push(e.data); };
      this.#mediaRec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(this.#recChunks, { type: "audio/webm" });
        await this.#transcribeFile(blob, ".webm");
      };
      this.#mediaRec.start();
      btn.classList.add("active");
      this.#toast(t("toast_recording"));
    } catch {
      $("#audio-picker").click();
    }
  }

  async #transcribeFile(fileOrBlob, ext = "") {
    const name = fileOrBlob.name || `audio${ext || ".webm"}`;
    const dotExt = ext || (name.includes(".") ? "." + name.split(".").pop() : ".webm");
    try {
      this.#toast(t("toast_transcribing"));
      const r = await api.upload(`/api/audio/transcribe?ext=${encodeURIComponent(dotExt)}`, fileOrBlob);
      if (r.text) {
        const ta = $("#composer-input");
        ta.value = (ta.value ? ta.value + " " : "") + r.text.trim();
        this.#autoGrow(ta);
        ta.focus();
      }
    } catch (err) {
      this.#toast(t("toast_transcribe_error", { err: err.message }), "err");
    }
  }

  async #playTts(text) {
    this.#stopAudio();
    try {
      const blob = await api.fetchBlob("/api/audio/tts", { text });
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      this.#audioEl = audio;
      $("#btn-stop-audio").classList.remove("hidden");
      audio.onended = () => {
        URL.revokeObjectURL(url);
        $("#btn-stop-audio").classList.add("hidden");
        this.#audioEl = null;
      };
      await audio.play();
    } catch (err) {
      this.#toast(t("toast_tts_error", { err: err.message }), "err");
    }
  }

  #stopAudio() {
    if (this.#audioEl) {
      this.#audioEl.pause();
      this.#audioEl = null;
    }
    $("#btn-stop-audio").classList.add("hidden");
  }

  // Command Palette (Ctrl+K)
  #paletteItems() {
    const sv = this.#store.get("server") || {};
    const items = [
      { label: t("pal_new_chat"), group: t("pal_grp_action"), run: () => this.#newChat() },
      { label: t("pal_models_mgr"), group: t("pal_grp_view"), run: () => this.#managers?.open("models") },
      { label: t("pal_runtime_mgr"), group: t("pal_grp_view"), run: () => this.#managers?.open("runtime") },
      { label: t("pal_settings"), group: t("pal_grp_view"), run: () => this.#openSettingsModal() },
      { label: t("pal_toggle_theme"), group: t("pal_grp_view"), run: () => this.#toggleDarkLightTheme() },
      ...AlmondApp.#THEMES.map((th) => ({
        label: `${t("srv_theme_label")}: ${th.label}`,
        group: t("pal_grp_view"),
        run: () => this.#applyTheme(th.id),
      })),
      ...SUPPORTED_LANGS.map((l) => ({
        label: `${t("pal_toggle_lang")} → ${l.label}`,
        group: t("pal_grp_view"),
        run: () => this.#applyLang(l.code, true),
      })),
      { label: t("pal_toggle_sidebar"), group: t("pal_grp_view"), run: () => this.#toggleSidebar() },
      { label: t("pal_open_monitor"), group: t("pal_grp_inspector"), run: () => this.#openInspector("monitor") },
      { label: t("pal_open_agent"), group: t("pal_grp_inspector"), run: () => this.#openInspector("agent") },
      { label: t("pal_open_orch"), group: t("pal_grp_inspector"), run: () => this.#openInspector("orch") },
      { label: t("pal_open_diff"), group: t("pal_grp_inspector"), run: () => this.#openInspector("diff") },
      { label: t("pal_open_git"), group: t("pal_grp_inspector"), run: () => this.#openInspector("git") },
      { label: t("pal_open_artifacts"), group: t("pal_grp_inspector"), run: () => this.#openInspector("artifacts") },
      { label: t("pal_ref_artifact"), group: t("pal_grp_action"), run: () => this.#openRefArtifactModal() },
      { label: t("pal_toggle_term"), group: t("pal_grp_view"), run: () => this.#toggleTerminal() },
      { label: t("pal_open_tasks"), group: t("pal_grp_inspector"), run: () => this.#openInspector("tasks") },
      { label: t("pal_compact"), group: t("pal_grp_action"), run: () => api.post("/api/chat/compact") },
      { label: t("pal_forget"), group: t("pal_grp_action"), run: () => api.post("/api/chat/forget").then(() => this.#toast(t("toast_cache_cleared", { pool: "?", disk: "?" }), "ok")) },
      { label: t("pal_export"), group: t("pal_grp_action"), run: () => this.#exportChat() },
      ...(sv.models || []).map((m) => ({
        label: t("pal_switch_model", { id: m.id }),
        group: t("pal_grp_model"),
        run: () => api.post("/api/models/pick", { model: m.id }),
      })),
      ...(sv.commands || []).map((c) => ({
        label: `/${c.name}${c.args ? " " + c.args : ""} — ${c.desc}`,
        group: t("pal_grp_command"),
        run: () => {
          const ta = $("#composer-input");
          ta.value = `/${c.name} `;
          ta.focus();
        },
      })),
    ];
    return items;
  }

  #openPalette() {
    $("#palette-modal").classList.remove("hidden");
    const inp = $("#palette-input");
    inp.value = "";
    this.#paletteActive = 0;
    this.#renderPaletteList();
    inp.focus();
  }

  #renderPaletteList() {
    const q = ($("#palette-input").value || "").trim().toLowerCase();
    this.#paletteMatches = this.#paletteItems().filter((x) => !q || x.label.toLowerCase().includes(q) || x.group.toLowerCase().includes(q)).slice(0, 30);
    if (this.#paletteActive >= this.#paletteMatches.length) this.#paletteActive = 0;
    $("#palette-list").innerHTML = this.#paletteMatches.map((it, i) =>
      `<button class="palette-item ${i === this.#paletteActive ? "active" : ""}" data-pal-idx="${i}">` +
      `<span>${escapeHtml(it.label)}</span><span class="grp">${escapeHtml(it.group)}</span></button>`
    ).join("");
  }

  #handlePaletteKey(e) {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      this.#paletteActive = (this.#paletteActive + 1) % Math.max(1, this.#paletteMatches.length);
      this.#renderPaletteList();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      this.#paletteActive = (this.#paletteActive - 1 + this.#paletteMatches.length) % Math.max(1, this.#paletteMatches.length);
      this.#renderPaletteList();
    } else if (e.key === "Enter" && this.#paletteMatches.length) {
      e.preventDefault();
      this.#runPaletteItem(this.#paletteActive);
    }
  }

  #runPaletteItem(idx) {
    const it = this.#paletteMatches[idx];
    $("#palette-modal").classList.add("hidden");
    if (it?.run) Promise.resolve(it.run()).catch((err) => this.#toast(err.message, "err"));
  }

  #autoGrow(ta) {
    ta.style.height = "auto";
    ta.style.height = `${Math.min(220, ta.scrollHeight)}px`;
  }

  #scrollToBottom(force) {
    const el = $("#chat-scroll");
    if (!el) return;
    if (force || this.#store.get("autoScroll")) {
      el.scrollTop = el.scrollHeight;
      if (force) {
        this.#store.set({ autoScroll: true }, "scroll-internal");
        $("#btn-jump-bottom").classList.add("hidden");
      }
    }
  }

  #scrollToBottomDeferred() {
    this.#scrollToBottom(true);
    requestAnimationFrame(() => {
      this.#scrollToBottom(true);
      setTimeout(() => this.#scrollToBottom(true), 60);
    });
  }

  #toast(msg, kind = "") {
    const c = $("#toast-container");
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    c.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 200ms";
      setTimeout(() => el.remove(), 220);
    }, kind === "err" ? 5000 : 3000);
  }
}

new AlmondApp();
