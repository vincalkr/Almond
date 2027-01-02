// tools/gui/web/managers.js — In-app GGUF Model Manager & Precompiled Runtime Manager controller.

import { api } from "./api.js";
import { escapeHtml } from "./markdown.js";
import { fmtBytes } from "./store.js";
import { t } from "./i18n.js";

const KIND_LABELS = {
  vision: "vision",
  configs: "configs",
  whisper: "STT (Whisper)",
  piper: "TTS (Piper)",
  "gui-agent": "Computer-Use (MAI-UI)",
};

function fmtKind(kind) {
  return KIND_LABELS[kind] || kind;
}

const $ = (sel, root = document) => root.querySelector(sel);

function fmtSpeed(bps) {
  if (!bps || bps <= 0) return "";
  if (bps >= 1e9) return `${(bps / 1e9).toFixed(2)} GB/s`;
  if (bps >= 1e6) return `${(bps / 1e6).toFixed(1)} MB/s`;
  if (bps >= 1e3) return `${(bps / 1e3).toFixed(0)} KB/s`;
  return `${Math.round(bps)} B/s`;
}

function fmtEta(sec) {
  if (sec == null || !Number.isFinite(sec) || sec < 0) return "";
  const s = Math.round(sec);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${s % 60}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

function cmpVersion(a, b) {
  const pa = String(a || "").replace(/^v/i, "").split(".").map((n) => parseInt(n, 10) || 0);
  const pb = String(b || "").replace(/^v/i, "").split(".").map((n) => parseInt(n, 10) || 0);
  const len = Math.max(pa.length, pb.length);
  for (let i = 0; i < len; i++) {
    const da = pa[i] || 0;
    const db = pb[i] || 0;
    if (da !== db) return da > db ? 1 : -1;
  }
  return 0;
}

function fmtVer(ver) {
  const s = String(ver || "").trim();
  if (!s) return "";
  if (s === "local") return s;
  return s.startsWith("v") ? s : `v${s}`;
}

export class ManagersUI {
  #toast;
  #tab = "models";
  #localData = null;
  #inspectData = null;
  #rtStatus = null;
  #rtCatalog = null;
  #jobs = new Map();
  #selectedQuants = new Set();
  #selectedExtras = new Set();
  #inspectLoading = false;
  #catalogLoading = false;
  #rtIncludeVision = true;
  #rtExtras = new Set(["whisper", "piper", "gui-agent"]);

  constructor({ toast }) {
    this.#toast = toast;
    this.#bind();
  }

  open(tab = "models") {
    this.#tab = tab === "runtime" ? "runtime" : "models";
    const modal = $("#mgr-modal");
    if (!modal) return;
    modal.classList.remove("hidden");
    this.#syncTabs();
    this.refreshAll();
  }

  rerender() {
    const modal = $("#mgr-modal");
    if (!modal || modal.classList.contains("hidden")) return;
    this.#syncTabs();
    this.#renderModelsTab();
    this.#renderRuntimeTab();
  }

  onDownloadProgress(job) {
    if (!job || !job.id) return;
    const prev = this.#jobs.get(job.id);
    this.#jobs.set(job.id, job);
    const finished = job.status === "done" && prev?.status !== "done";
    if (finished) {
      this.#toast(t("mgr_dl_done_toast", { title: job.title }), "ok");
      if (job.kind === "model") this.#loadModelsLocal();
      else if (job.kind === "runtime") {
        this.#loadRuntimeStatus();
        this.#loadRuntimeCatalog(false);
      }
    } else if (job.status === "error" && prev?.status !== "error") {
      this.#toast(t("mgr_dl_err_toast", { err: job.error || "failed" }), "err");
    }

    const modal = $("#mgr-modal");
    if (!modal || modal.classList.contains("hidden")) return;
    this.#renderJobsInPlace(job.kind);
  }

  async refreshAll() {
    if (this.#tab === "models") {
      await this.#loadModelsLocal();
    } else {
      await Promise.all([this.#loadRuntimeStatus(), this.#loadRuntimeCatalog(false)]);
    }
  }

  #bind() {
    $("#mgr-tabs")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-mgr-tab]");
      if (!btn) return;
      this.#tab = btn.dataset.mgrTab;
      this.#syncTabs();
      this.refreshAll();
    });

    $("#mgr-body-models")?.addEventListener("click", (e) => this.#handleModelsClick(e));
    $("#mgr-body-models")?.addEventListener("change", (e) => this.#handleModelsChange(e));
    $("#mgr-body-models")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && e.target.id === "mgr-hf-repo") {
        e.preventDefault();
        this.#inspectRepo();
      }
    });

    $("#mgr-body-runtime")?.addEventListener("click", (e) => this.#handleRuntimeClick(e));
    $("#mgr-body-runtime")?.addEventListener("change", (e) => {
      if (e.target.id === "mgr-rt-vision") {
        this.#rtIncludeVision = Boolean(e.target.checked);
        this.#renderRuntimeTab();
        return;
      }
      const ex = e.target.closest("[data-rt-extra]");
      if (ex) {
        if (ex.checked) this.#rtExtras.add(ex.dataset.rtExtra);
        else this.#rtExtras.delete(ex.dataset.rtExtra);
        this.#renderRuntimeTab();
      }
    });
  }

  #syncTabs() {
    document.querySelectorAll("[data-mgr-tab]").forEach((b) => {
      b.classList.toggle("active", b.dataset.mgrTab === this.#tab);
    });
    $("#mgr-body-models")?.classList.toggle("hidden", this.#tab !== "models");
    $("#mgr-body-runtime")?.classList.toggle("hidden", this.#tab !== "runtime");
  }

  async #loadModelsLocal() {
    try {
      const d = await api.get("/api/models-mgr/local");
      this.#localData = d;
      for (const j of d.jobs || []) this.#jobs.set(j.id, j);
      this.#renderModelsTab();
    } catch (err) {
      this.#toast(err.message, "err");
    }
  }

  async #inspectRepo() {
    const repoInp = $("#mgr-hf-repo");
    const subInp = $("#mgr-hf-subdir");
    const repo = (repoInp?.value || "").trim();
    if (!repo) {
      repoInp?.focus();
      return;
    }
    const subdir = (subInp?.value || "").trim() || undefined;
    this.#inspectLoading = true;
    this.#renderInspectArea();
    try {
      const d = await api.post("/api/models-mgr/inspect", { repo, subdir });
      this.#inspectData = d;
      this.#selectedQuants.clear();
      this.#selectedExtras.clear();
      this.#renderInspectArea();
    } catch (err) {
      this.#inspectData = { error: err.message, repo };
      this.#renderInspectArea();
      this.#toast(err.message, "err");
    } finally {
      this.#inspectLoading = false;
      this.#renderInspectArea();
    }
  }

  async #startModelDownload() {
    if (!this.#inspectData || this.#inspectData.error) return;
    const quants = Array.from(this.#selectedQuants);
    const extras = Array.from(this.#selectedExtras);
    if (!quants.length && !extras.length) {
      this.#toast(t("mgr_pick_one"), "err");
      return;
    }
    const subdir = ($("#mgr-hf-subdir")?.value || "").trim() || undefined;
    try {
      const r = await api.post("/api/models-mgr/download", {
        repo: this.#inspectData.repo,
        rev: this.#inspectData.rev || "main",
        quants,
        extras,
        subdir,
      });
      if (r.job) this.#jobs.set(r.job.id, r.job);
      this.#selectedQuants.clear();
      this.#selectedExtras.clear();
      this.#renderInspectArea();
      this.#renderJobsInPlace("model");
      this.#toast(t("mgr_dl_started"), "ok");
    } catch (err) {
      this.#toast(err.message, "err");
    }
  }

  async #saveHfToken(clear = false) {
    const inp = $("#mgr-hf-token");
    const token = clear ? "" : (inp?.value || "").trim();
    if (!clear && !token) return;
    try {
      const r = await api.post("/api/models-mgr/hf-token", clear ? { clear: true } : { token });
      if (this.#localData) this.#localData.has_hf_token = Boolean(r.has_hf_token);
      if (inp) inp.value = "";
      this.#renderModelsTab();
      this.#toast(clear ? t("mgr_hf_token_cleared") : t("mgr_hf_token_saved"), "ok");
    } catch (err) {
      this.#toast(err.message, "err");
    }
  }

  async #handleModelsChange(e) {
    const q = e.target.closest("[data-mgr-quant]");
    if (q) {
      if (q.checked) this.#selectedQuants.add(q.dataset.mgrQuant);
      else this.#selectedQuants.delete(q.dataset.mgrQuant);
      this.#syncDownloadButton();
      return;
    }
    const ex = e.target.closest("[data-mgr-extra]");
    if (ex) {
      if (ex.checked) this.#selectedExtras.add(ex.dataset.mgrExtra);
      else this.#selectedExtras.delete(ex.dataset.mgrExtra);
      this.#syncDownloadButton();
    }
  }

  async #handleModelsClick(e) {
    const btn = e.target.closest("[data-mgr-act]");
    if (!btn) return;
    const act = btn.dataset.mgrAct;
    const id = btn.dataset.id || "";
    try {
      if (act === "inspect") await this.#inspectRepo();
      else if (act === "refresh-local") await this.#loadModelsLocal();
      else if (act === "download") await this.#startModelDownload();
      else if (act === "hf-save") await this.#saveHfToken(false);
      else if (act === "hf-clear") await this.#saveHfToken(true);
      else if (act === "pick-models-dir") {
        const cur = this.#localData?.models_dir || undefined;
        const picked = await api.post("/api/fs/pick-dir", { start: cur, title: t("srv_modelsdir_label") });
        if (picked.path) {
          const r = await api.post("/api/models-mgr/models-dir", { path: picked.path });
          this.#localData = r;
          this.#renderModelsTab();
          this.#toast(t("mgr_models_dir_set", { path: r.models_dir }), "ok");
        }
      } else if (act === "reset-models-dir") {
        const r = await api.post("/api/models-mgr/models-dir", { reset: true });
        this.#localData = r;
        this.#renderModelsTab();
        this.#toast(t("mgr_models_dir_reset"), "ok");
      }
      else if (act === "pause" || act === "resume" || act === "cancel") {
        const r = await api.post(`/api/models-mgr/${act}`, { job_id: id });
        if (r.job) this.#jobs.set(r.job.id, r.job);
        this.#renderJobsInPlace("model");
      } else if (act === "delete-model") {
        if (!confirm(t("mgr_delete_confirm", { name: id }))) return;
        await api.post("/api/models-mgr/delete", { name: id });
        this.#toast(t("mgr_deleted_toast", { name: id }), "ok");
        await this.#loadModelsLocal();
      } else if (act === "prepare-model") {
        btn.disabled = true;
        this.#toast(t("mgr_preparing"));
        const r = await api.post("/api/models-mgr/prepare", { path: id });
        this.#toast(r.ok ? t("mgr_prepared_ok") : t("mgr_dl_err_toast", { err: r.error || "failed" }), r.ok ? "ok" : "err");
        await this.#loadModelsLocal();
      }
    } catch (err) {
      this.#toast(err.message, "err");
      btn.disabled = false;
    }
  }

  #syncDownloadButton() {
    const btn = $("#mgr-btn-download");
    if (!btn || !this.#inspectData) return;
    let bytes = 0;
    for (const q of this.#inspectData.quants || []) {
      if (this.#selectedQuants.has(q.quant)) bytes += q.size || 0;
    }
    for (const ex of this.#inspectData.extra || []) {
      if (this.#selectedExtras.has(ex.path)) bytes += ex.size || 0;
    }
    const count = this.#selectedQuants.size + this.#selectedExtras.size;
    btn.disabled = count === 0;
    btn.textContent = count > 0
      ? t("mgr_download_sel", { n: count, size: fmtBytes(bytes) })
      : t("mgr_download_btn");
  }

  #jobsHtml(kind) {
    const list = Array.from(this.#jobs.values())
      .filter((j) => j.kind === kind)
      .sort((a, b) => (b.created_at || 0) - (a.created_at || 0))
      .slice(0, 12);
    if (!list.length) return "";
    return list.map((j) => {
      const active = j.status === "running" || j.status === "queued";
      const paused = j.status === "paused";
      const err = j.status === "error";
      const pct = Number(j.percent || 0).toFixed(1);
      const barCls = j.status === "done" ? "ok" : (err ? "err" : "info");
      const meta = [
        `${fmtBytes(j.downloaded || 0)} / ${j.total ? fmtBytes(j.total) : "?"}`,
        `${pct}%`,
        active ? fmtSpeed(j.speed_bps) : "",
        active && j.eta_s != null ? `ETA ${fmtEta(j.eta_s)}` : "",
      ].filter(Boolean).join(" · ");
      const stCls = j.status === "done" ? "ok" : (err ? "err" : (active ? "info" : ""));
      return (
        `<div class="mgr-job" data-job-id="${escapeHtml(j.id)}">` +
          `<div class="mgr-job-head">` +
            `<strong class="mgr-job-title">${escapeHtml(j.title)}</strong>` +
            `<div class="row-gap">` +
              `<span class="mgr-badge">${escapeHtml(j.engine || "http")}</span>` +
              `<span class="mgr-badge ${stCls}">${escapeHtml(t(`mgr_st_${j.status}`))}</span>` +
            `</div>` +
          `</div>` +
          `<div class="progress-bar ${barCls}"><div style="width:${Math.min(100, Math.max(0, Number(j.percent || 0)))}%"></div></div>` +
          `<div class="mgr-job-foot">` +
            `<span class="dim mono">${escapeHtml(err && j.error ? j.error : meta)}</span>` +
            `<div class="row-gap">` +
              (active ? `<button class="btn sm" type="button" data-mgr-act="pause" data-id="${escapeHtml(j.id)}">${escapeHtml(t("mgr_pause"))}</button>` : "") +
              (paused || err ? `<button class="btn sm" type="button" data-mgr-act="resume" data-id="${escapeHtml(j.id)}">${escapeHtml(t("mgr_resume"))}</button>` : "") +
              (active || paused ? `<button class="btn sm danger" type="button" data-mgr-act="cancel" data-id="${escapeHtml(j.id)}">${escapeHtml(t("cancel_btn"))}</button>` : "") +
            `</div>` +
          `</div>` +
        `</div>`
      );
    }).join("");
  }

  #renderJobsInPlace(kind) {
    const id = kind === "runtime" ? "#mgr-rt-jobs" : "#mgr-model-jobs";
    const el = $(id);
    if (!el) return;
    const html = this.#jobsHtml(kind);
    el.innerHTML = html;
    el.parentElement?.classList.toggle("hidden", !html);
  }

  #renderInspectArea() {
    const el = $("#mgr-inspect-area");
    if (!el) return;
    if (this.#inspectLoading) {
      el.innerHTML = `<div class="mgr-empty"><span class="spinner"></span> ${escapeHtml(t("mgr_inspecting"))}</div>`;
      return;
    }
    const d = this.#inspectData;
    if (!d) {
      el.innerHTML = "";
      return;
    }
    if (d.error) {
      el.innerHTML = `<div class="srv-status-box err">${escapeHtml(d.error)}</div>`;
      return;
    }
    const qRows = (d.quants || []).map((q) => {
      const checked = this.#selectedQuants.has(q.quant) ? "checked" : "";
      return (
        `<label class="mgr-file-row">` +
          `<input type="checkbox" data-mgr-quant="${escapeHtml(q.quant)}" ${checked}>` +
          `<span class="mgr-file-name mono">${escapeHtml(q.quant)}</span>` +
          `<span class="dim mono">${q.files}f</span>` +
          `<span class="mono">${escapeHtml(fmtBytes(q.size))}</span>` +
          (q.installed ? `<span class="mgr-badge ok">${escapeHtml(t("mgr_installed"))}</span>` : "") +
        `</label>`
      );
    }).join("");
    const xRows = (d.extra || []).map((ex) => {
      const checked = this.#selectedExtras.has(ex.path) ? "checked" : "";
      return (
        `<label class="mgr-file-row">` +
          `<input type="checkbox" data-mgr-extra="${escapeHtml(ex.path)}" ${checked}>` +
          `<span class="mgr-file-name mono">${escapeHtml(ex.path)}</span>` +
          `<span class="mono">${escapeHtml(fmtBytes(ex.size))}</span>` +
          (ex.installed ? `<span class="mgr-badge ok">${escapeHtml(t("mgr_installed"))}</span>` : "") +
        `</label>`
      );
    }).join("");

    el.innerHTML =
      `<div class="mgr-inspect-box">` +
        `<div class="mgr-sec-head">` +
          `<span class="mono">${escapeHtml(d.repo)} · ${escapeHtml(d.dest_name)}/</span>` +
          `<button class="btn sm primary" id="mgr-btn-download" type="button" data-mgr-act="download" disabled>${escapeHtml(t("mgr_download_btn"))}</button>` +
        `</div>` +
        (qRows ? `<div class="mgr-sub-label">${escapeHtml(t("mgr_quants"))}</div><div class="mgr-file-list">${qRows}</div>` : "") +
        (xRows ? `<div class="mgr-sub-label">${escapeHtml(t("mgr_extras"))}</div><div class="mgr-file-list">${xRows}</div>` : "") +
        (!qRows && !xRows ? `<div class="dim" style="font-size:12px">${escapeHtml(t("mgr_no_gguf"))}</div>` : "") +
      `</div>`;
    this.#syncDownloadButton();
  }

  #renderModelsTab() {
    const body = $("#mgr-body-models");
    if (!body) return;
    const curRepo = $("#mgr-hf-repo")?.value || "";
    const curSub = $("#mgr-hf-subdir")?.value || "";
    const d = this.#localData || { items: [], free_bytes: 0, models_dir: "", aria2_available: false, has_hf_token: false };
    const jobsHtml = this.#jobsHtml("model");

    const localRows = (d.items || []).map((it) => {
      const badges = [
        it.gguf_count ? `<span class="mgr-badge">${it.gguf_count} GGUF</span>` : "",
        it.safetensors_count ? `<span class="mgr-badge">${it.safetensors_count} ST</span>` : "",
        it.has_mmproj ? `<span class="mgr-badge info">vision</span>` : "",
        it.has_mtp ? `<span class="mgr-badge info">MTP</span>` : "",
        it.in_router ? `<span class="mgr-badge ok">router</span>` : "",
        it.has_partial ? `<span class="mgr-badge warn">partial</span>` : "",
      ].filter(Boolean).join("");
      return (
        `<div class="mgr-item">` +
          `<div class="mgr-item-info">` +
            `<div class="mgr-item-title">${escapeHtml(it.name)}</div>` +
            `<div class="mgr-item-meta"><span class="mono">${escapeHtml(fmtBytes(it.size))}</span>${badges}</div>` +
          `</div>` +
          `<div class="row-gap">` +
            (it.preparable ? `<button class="btn sm" type="button" data-mgr-act="prepare-model" data-id="${escapeHtml(it.primary_gguf)}">${escapeHtml(t("mgr_prepare"))}</button>` : "") +
            `<button class="btn sm danger" type="button" data-mgr-act="delete-model" data-id="${escapeHtml(it.name)}">${escapeHtml(t("mgr_delete"))}</button>` +
          `</div>` +
        `</div>`
      );
    }).join("");

    body.innerHTML =
      `<section class="mgr-section">` +
        `<div class="mgr-sec-head">` +
          `<span>${escapeHtml(t("mgr_hf_title"))}</span>` +
          `<span class="mgr-badge ${d.aria2_available ? "ok" : ""}">${d.aria2_available ? "aria2c" : "http"}</span>` +
        `</div>` +
        `<div class="srv-key-row">` +
          `<input class="mgr-input" type="text" id="mgr-hf-repo" placeholder="${escapeHtml(t("mgr_hf_ph"))}" value="${escapeHtml(curRepo)}" autocomplete="off" spellcheck="false">` +
          `<input class="mgr-input mgr-subdir" type="text" id="mgr-hf-subdir" placeholder="${escapeHtml(t("mgr_subdir_ph"))}" value="${escapeHtml(curSub)}" autocomplete="off" spellcheck="false">` +
          `<button class="btn sm primary" type="button" data-mgr-act="inspect">${escapeHtml(t("mgr_inspect"))}</button>` +
        `</div>` +
        `<div class="srv-key-row" style="margin-top:6px">` +
          `<input class="mgr-input" type="password" id="mgr-hf-token" placeholder="${escapeHtml(d.has_hf_token ? t("mgr_hf_token_ph_saved") : t("mgr_hf_token_ph"))}" autocomplete="off">` +
          `<button class="btn sm" type="button" data-mgr-act="hf-save">${escapeHtml(t("mgr_hf_save"))}</button>` +
          (d.has_hf_token ? `<button class="btn sm danger" type="button" data-mgr-act="hf-clear">${escapeHtml(t("srv_key_clear"))}</button>` : "") +
        `</div>` +
        `<div id="mgr-inspect-area"></div>` +
      `</section>` +
      `<section class="mgr-section ${jobsHtml ? "" : "hidden"}">` +
        `<div class="mgr-sec-head"><span>${escapeHtml(t("mgr_downloads"))}</span></div>` +
        `<div class="mgr-list" id="mgr-model-jobs">${jobsHtml}</div>` +
      `</section>` +
      `<section class="mgr-section">` +
        `<div class="mgr-sec-head">` +
          `<span>${escapeHtml(t("mgr_local_title"))}</span>` +
          `<div class="row-gap">` +
            `<span class="dim mono" style="font-size:11px">${escapeHtml(t("mgr_disk_free", { size: fmtBytes(d.free_bytes || 0) }))}</span>` +
            `<button class="btn sm" type="button" data-mgr-act="refresh-local">${escapeHtml(t("art_refresh"))}</button>` +
          `</div>` +
        `</div>` +
        `<div class="srv-key-row" style="margin-bottom:8px">` +
          `<div class="dim mono" style="flex:1;font-size:10.5px;word-break:break-all">${escapeHtml(d.models_dir || "")}</div>` +
          `<button class="btn sm" type="button" data-mgr-act="pick-models-dir">${escapeHtml(t("mgr_change_dir"))}</button>` +
          (d.is_custom_models_dir ? `<button class="btn sm" type="button" data-mgr-act="reset-models-dir">${escapeHtml(t("srv_modelsdir_default"))}</button>` : "") +
        `</div>` +
        `<div class="mgr-list">${localRows || `<div class="dim" style="font-size:12px">${escapeHtml(t("mgr_no_local"))}</div>`}</div>` +
      `</section>`;

    this.#renderInspectArea();
  }

  async #loadRuntimeStatus() {
    try {
      const d = await api.get("/api/runtime/status");
      this.#rtStatus = d;
      for (const j of d.jobs || []) this.#jobs.set(j.id, j);
      this.#renderRuntimeTab();
    } catch (err) {
      this.#toast(err.message, "err");
    }
  }

  async #loadRuntimeCatalog(force = false) {
    this.#catalogLoading = true;
    this.#renderRuntimeTab();
    try {
      const d = await api.get(`/api/runtime/catalog${force ? "?refresh=1" : ""}`);
      this.#rtCatalog = d;
    } catch (err) {
      this.#rtCatalog = { ok: false, releases: [], error: err.message };
    } finally {
      this.#catalogLoading = false;
      this.#renderRuntimeTab();
    }
  }

  async #handleRuntimeClick(e) {
    const btn = e.target.closest("[data-rt-act], [data-mgr-act]");
    if (!btn) return;
    if (btn.dataset.mgrAct) {
      const act = btn.dataset.mgrAct;
      const id = btn.dataset.id || "";
      try {
        if (act === "cancel") {
          const r = await api.post("/api/runtime/cancel", { job_id: id });
          if (r.job) this.#jobs.set(r.job.id, r.job);
          this.#renderJobsInPlace("runtime");
        }
      } catch (err) {
        this.#toast(err.message, "err");
      }
      return;
    }
    const act = btn.dataset.rtAct;
    const rid = btn.dataset.id || "";
    const ver = btn.dataset.ver || "";
    try {
      if (act === "refresh") {
        await Promise.all([this.#loadRuntimeStatus(), this.#loadRuntimeCatalog(true)]);
      } else if (act === "install") {
        const r = await api.post("/api/runtime/install", {
          id: rid,
          version: ver,
          include_vision: this.#rtIncludeVision,
          extras: Array.from(this.#rtExtras),
        });
        if (r.job) this.#jobs.set(r.job.id, r.job);
        this.#renderJobsInPlace("runtime");
        this.#toast(t("mgr_dl_started"), "ok");
      } else if (act === "activate") {
        const r = await api.post("/api/runtime/activate", { id: rid, version: ver });
        if (r.status) this.#rtStatus = r.status;
        this.#renderRuntimeTab();
        this.#toast(t("mgr_rt_activated"), "ok");
      } else if (act === "rollback") {
        const r = await api.post("/api/runtime/rollback", {});
        if (r.status) this.#rtStatus = r.status;
        this.#renderRuntimeTab();
        this.#toast(t("mgr_rt_rolled_back"), "ok");
      } else if (act === "remove") {
        if (!confirm(t("mgr_rt_remove_confirm", { name: `${rid} ${ver}` }))) return;
        const r = await api.post("/api/runtime/remove", { id: rid, version: ver });
        if (r.status) this.#rtStatus = r.status;
        this.#renderRuntimeTab();
        this.#toast(t("mgr_deleted_toast", { name: `${rid}@${ver}` }), "ok");
      }
    } catch (err) {
      this.#toast(err.message, "err");
    }
  }

  #renderRuntimeTab() {
    const body = $("#mgr-body-runtime");
    if (!body) return;
    const st = this.#rtStatus || { os: "-", arch: "-", amd_gpus: [], system_libs: [], installed: [], active: "", previous: "", free_bytes: 0 };
    const cat = this.#rtCatalog;
    const jobsHtml = this.#jobsHtml("runtime");

    const libChips = (st.system_libs || []).map((l) =>
      `<span class="srv-chk ${l.ok ? "ok" : ""}">${l.ok ? "✓" : "○"} ${escapeHtml(l.name)}</span>`
    ).join("");
    const gpuText = (st.amd_gpus || []).length ? st.amd_gpus.join(", ") : t("mgr_no_amd_gpu");

    const compatReleases = (cat?.ok ? (cat.releases || []) : []).filter((r) => r.compatible && r.kind !== "extras");
    const installedById = new Map();
    for (const it of st.installed || []) {
      if (!it.id || it.id === "local-repo") continue;
      const prev = installedById.get(it.id);
      if (!prev || cmpVersion(it.version, prev.version) > 0) installedById.set(it.id, it);
    }

    const instRows = (st.installed || []).map((it) => {
      const verText = fmtVer(it.version);
      const newer = it.id !== "local-repo"
        ? compatReleases
            .filter((r) => r.id === it.id && !r.installed && cmpVersion(r.engine_version, it.version) > 0)
            .sort((a, b) => cmpVersion(b.engine_version, a.engine_version))[0] || null
        : null;
      return (
        `<div class="mgr-item ${it.active ? "active" : ""}">` +
          `<div class="mgr-item-info">` +
            `<div class="mgr-item-title">${escapeHtml(it.label || it.key)}${verText ? ` <span class="mgr-badge mono" style="font-weight:500">${escapeHtml(verText)}</span>` : ""}</div>` +
            `<div class="mgr-item-meta">` +
              `<span class="mono">${escapeHtml(fmtBytes(it.size || 0))}</span>` +
              (it.active ? `<span class="mgr-badge ok">${escapeHtml(t("mgr_active"))}</span>` : "") +
              (newer ? `<span class="mgr-badge warn">${escapeHtml(t("mgr_update_avail", { ver: fmtVer(newer.engine_version) }))}</span>` : "") +
              (it.has_vision ? `<span class="mgr-badge info">vision</span>` : "") +
              (it.has_vision_hy4 ? `<span class="mgr-badge info">hy4-vision</span>` : "") +
              (it.has_configs ? `<span class="mgr-badge">configs</span>` : "") +
              (it.extras || []).map((k) => `<span class="mgr-badge info">${escapeHtml(fmtKind(k))}</span>`).join("") +
              (it.id === "local-repo" ? `<span class="mgr-badge info">repo</span>` : "") +
            `</div>` +
          `</div>` +
          `<div class="row-gap">` +
            (newer ? `<button class="btn sm primary" type="button" data-rt-act="install" data-id="${escapeHtml(newer.id)}" data-ver="${escapeHtml(newer.engine_version)}">${escapeHtml(t("mgr_update"))}</button>` : "") +
            (!it.active ? `<button class="btn sm primary" type="button" data-rt-act="activate" data-id="${escapeHtml(it.id)}" data-ver="${escapeHtml(it.version)}">${escapeHtml(t("mgr_activate"))}</button>` : "") +
            (it.removable ? `<button class="btn sm danger" type="button" data-rt-act="remove" data-id="${escapeHtml(it.id)}" data-ver="${escapeHtml(it.version)}">${escapeHtml(t("mgr_delete"))}</button>` : "") +
          `</div>` +
        `</div>`
      );
    }).join("");

    const extraInstRows = (st.installed_extras || []).map((ex) =>
      `<div class="mgr-item">` +
        `<div class="mgr-item-info">` +
          `<div class="mgr-item-title">${escapeHtml(fmtKind(ex.kind))} <span class="dim mono" style="font-weight:400">${escapeHtml(ex.version)}</span></div>` +
          `<div class="mgr-item-meta">` +
            `<span class="mono">${escapeHtml(fmtBytes(ex.size || 0))}</span>` +
            `<span class="mgr-badge ok">${escapeHtml(t("mgr_extras_tag"))}</span>` +
          `</div>` +
        `</div>` +
        `<div class="row-gap">` +
          `<button class="btn sm danger" type="button" data-rt-act="remove" data-id="extras:${escapeHtml(ex.kind)}" data-ver="${escapeHtml(ex.version)}">${escapeHtml(t("mgr_delete"))}</button>` +
        `</div>` +
      `</div>`
    ).join("");

    let catHtml = "";
    if (this.#catalogLoading) {
      catHtml = `<div class="mgr-empty"><span class="spinner"></span> ${escapeHtml(t("mgr_loading_catalog"))}</div>`;
    } else if (!cat) {
      catHtml = "";
    } else if (!cat.ok) {
      catHtml = `<div class="srv-status-box err">${escapeHtml(cat.error || "offline")}</div>`;
    } else if (!(cat.releases || []).length) {
      catHtml = `<div class="dim" style="font-size:12px">${escapeHtml(t("mgr_no_releases"))}</div>`;
    } else {
      catHtml = cat.releases.map((rel) => {
        const pickedAssets = (rel.assets || []).filter((a) => {
          if (!a.optional) return true;
          const ak = a.kind || "engine";
          if (ak === "vision") return this.#rtIncludeVision;
          return this.#rtExtras.has(ak);
        });
        const size = pickedAssets.reduce((s, a) => s + (Number(a.size) || 0), 0);
        const modTags = (rel.assets || [])
          .filter((a) => a.kind && a.kind !== "engine")
          .map((a) => `<span class="mgr-badge">${escapeHtml(fmtKind(a.kind))}</span>`)
          .join("");
        const canInstall = !rel.installed && rel.compatible && pickedAssets.length > 0;
        const instMatch = installedById.get(rel.id);
        const isUpdate = Boolean(canInstall && rel.kind !== "extras" && instMatch && cmpVersion(rel.engine_version, instMatch.version) > 0);
        const relVerText = fmtVer(rel.engine_version);
        return (
          `<div class="mgr-item">` +
            `<div class="mgr-item-info">` +
              `<div class="mgr-item-title">${escapeHtml(rel.label || rel.key)}${relVerText ? ` <span class="mgr-badge mono" style="font-weight:500">${escapeHtml(relVerText)}</span>` : ""}</div>` +
              `<div class="mgr-item-meta">` +
                `<span class="mono">${escapeHtml(rel.os || "?")} / ${escapeHtml(rel.arch || "?")}</span>` +
                (size ? `<span class="mono">· ${escapeHtml(fmtBytes(size))}</span>` : "") +
                (rel.compatible ? `<span class="mgr-badge ok">${escapeHtml(t("mgr_compat"))}</span>` : `<span class="mgr-badge warn">${escapeHtml(t("mgr_incompat"))}</span>`) +
                (rel.kind === "extras" ? `<span class="mgr-badge info">${escapeHtml(t("mgr_extras_tag"))}</span>` : "") +
                modTags +
                (rel.installed ? `<span class="mgr-badge info">${escapeHtml(t("mgr_installed"))}</span>` : "") +
              `</div>` +
            `</div>` +
            `<div class="row-gap">` +
              (canInstall
                ? `<button class="btn sm primary" type="button" data-rt-act="install" data-id="${escapeHtml(rel.id)}" data-ver="${escapeHtml(rel.engine_version)}">${escapeHtml(t(isUpdate ? "mgr_update" : "mgr_install"))}</button>`
                : "") +
            `</div>` +
          `</div>`
        );
      }).join("");
    }

    const extraChk = (kind, label) =>
      `<label class="check-item" style="font-size:11.5px"><input type="checkbox" data-rt-extra="${kind}" ${this.#rtExtras.has(kind) ? "checked" : ""}><span>${label}</span></label>`;

    body.innerHTML =
      `<section class="mgr-section">` +
        `<div class="mgr-sec-head">` +
          `<span>${escapeHtml(t("mgr_hw_title"))}</span>` +
          `<span class="dim mono" style="font-size:11px">${escapeHtml(st.os)} / ${escapeHtml(st.arch)} · ${escapeHtml(gpuText)}</span>` +
        `</div>` +
        (libChips ? `<div class="srv-checks">${libChips}</div>` : "") +
      `</section>` +
      `<section class="mgr-section ${jobsHtml ? "" : "hidden"}">` +
        `<div class="mgr-sec-head"><span>${escapeHtml(t("mgr_downloads"))}</span></div>` +
        `<div class="mgr-list" id="mgr-rt-jobs">${jobsHtml}</div>` +
      `</section>` +
      `<section class="mgr-section">` +
        `<div class="mgr-sec-head">` +
          `<span>${escapeHtml(t("mgr_rt_installed"))}</span>` +
          `<div class="row-gap">` +
            (st.previous ? `<button class="btn sm" type="button" data-rt-act="rollback">${escapeHtml(t("mgr_rollback"))}</button>` : "") +
            `<span class="dim mono" style="font-size:11px">${escapeHtml(t("mgr_disk_free", { size: fmtBytes(st.free_bytes || 0) }))}</span>` +
          `</div>` +
        `</div>` +
        `<div class="mgr-list">${instRows || `<div class="dim" style="font-size:12px">${escapeHtml(t("mgr_rt_none"))}</div>`}${extraInstRows}</div>` +
      `</section>` +
      `<section class="mgr-section">` +
        `<div class="mgr-sec-head">` +
          `<span>${escapeHtml(t("mgr_rt_catalog"))}</span>` +
          `<button class="btn sm" type="button" data-rt-act="refresh">${escapeHtml(t("art_refresh"))}</button>` +
        `</div>` +
        `<div class="row-gap" style="flex-wrap:wrap;gap:12px">` +
          `<label class="check-item" style="font-size:11.5px"><input type="checkbox" id="mgr-rt-vision" ${this.#rtIncludeVision ? "checked" : ""}><span>${escapeHtml(t("mgr_include_vision"))}</span></label>` +
          extraChk("whisper", fmtKind("whisper")) +
          extraChk("piper", fmtKind("piper")) +
          extraChk("gui-agent", fmtKind("gui-agent")) +
        `</div>` +
        `<div class="mgr-list">${catHtml}</div>` +
      `</section>`;
  }
}
