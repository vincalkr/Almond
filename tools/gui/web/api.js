// tools/gui/web/api.js — Auth token handling, REST helpers, and SSE client with auto-reconnect.

const params = new URLSearchParams(window.location.search);
let TOKEN = params.get("token") || sessionStorage.getItem("almond_token") || "";
if (params.has("token")) {
  sessionStorage.setItem("almond_token", TOKEN);
  const cleanUrl = window.location.pathname + window.location.hash;
  window.history.replaceState({}, "", cleanUrl || "/");
}

export function getToken() {
  return TOKEN;
}

async function request(method, path, body = undefined, extraHeaders = {}) {
  const headers = { "X-Almond-Token": TOKEN, ...extraHeaders };
  const opts = { method, headers };
  if (body !== undefined) {
    if (body instanceof Uint8Array || body instanceof Blob || body instanceof ArrayBuffer) {
      opts.body = body;
    } else {
      headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
  }
  const resp = await fetch(path, opts);
  const ct = resp.headers.get("content-type") || "";
  const data = ct.includes("application/json") ? await resp.json() : await resp.text();
  if (!resp.ok) {
    const msg = (data && typeof data === "object" && data.error) ? data.error : `HTTP ${resp.status}`;
    const err = new Error(msg);
    err.status = resp.status;
    err.data = data;
    throw err;
  }
  return data;
}

export const api = {
  get: (path) => request("GET", path),
  post: (path, body = {}) => request("POST", path, body),
  upload: (path, blob, ctype = "application/octet-stream") =>
    request("POST", path, blob, { "Content-Type": ctype }),
  async fetchBlob(path, body = {}) {
    const resp = await fetch(path, {
      method: "POST",
      headers: { "X-Almond-Token": TOKEN, "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      let msg = `HTTP ${resp.status}`;
      try {
        const j = await resp.json();
        if (j.error) msg = j.error;
      } catch {}
      throw new Error(msg);
    }
    return await resp.blob();
  },
};

export function connectSSE(handlers, onStatus) {
  let es = null;
  let retryMs = 600;
  let closed = false;

  const open = () => {
    if (closed) return;
    onStatus?.("connecting");
    es = new EventSource(`/api/events?token=${encodeURIComponent(TOKEN)}`);

    es.onopen = () => {
      retryMs = 600;
      onStatus?.("connected");
    };

    es.onerror = () => {
      onStatus?.("disconnected");
      if (es) { es.close(); es = null; }
      if (!closed) {
        setTimeout(open, retryMs);
        retryMs = Math.min(8000, retryMs * 1.6);
      }
    };

    for (const [ev, fn] of Object.entries(handlers)) {
      es.addEventListener(ev, (e) => {
        try {
          fn(JSON.parse(e.data));
        } catch (err) {
          console.error("SSE parse error", ev, err);
        }
      });
    }
  };

  open();
  return () => {
    closed = true;
    if (es) es.close();
  };
}
