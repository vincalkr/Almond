"""./almond --monitor in a terminal: the server's /metrics as a Textual app (panels, a minute of history per series,
the requests in a table).  It reads what monitor_text reads and nothing more; --monitor --plain, or an output that is
not a terminal, keeps the old text refreshed every second."""
import http.client
import time

from rich.markup import escape
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Header, ProgressBar, Sparkline, Static

ERRORS = (OSError, RuntimeError, ValueError, http.client.HTTPException)


def _f(x, nd=0):
    return "-" if x is None else f"{x:,.{nd}f}"


def _gb(b):
    return "-" if b is None else f"{b / 1e9:.1f}"


def _hist(h: dict, key: str) -> list[float]:
    return [float(v) for v in (h.get(key) or []) if isinstance(v, (int, float))] or [0.0]


def state_line(m: dict, model_id: str | None) -> str:
    live, eng = m.get("live") or {}, m.get("engine") or {}
    last = (m.get("requests") or [None])[0]
    state = live.get("state", "idle")
    if state == "reading":
        what = f"[yellow]reading the prompt[/] {_f(live.get('prompt_read'))} / {_f(live.get('prompt_total'))} tokens"
    elif state == "generating":
        what = (f"[green]generating[/] {_f(live.get('generated'))} tokens at {_f(live.get('tok_s'), 1)} tok/s"
                + (f" (mean {_f(live.get('tok_s_mean'), 1)})" if live.get("tok_s_mean") else ""))
    else:
        what = f"[dim]{state}[/]" + (f" - last: {_f(last.get('output_tokens'))} tokens at "
                                     f"{_f(last.get('decode_tok_s'), 1)} tok/s" if last else "")
    q = f", {live['queued']} queued" if live.get("queued") else ""
    if live.get("parallel"):
        q += f", {live.get('running', 0)} running in {live['parallel']} slots"
    return f"[b]{eng.get('model') or model_id or '?'}[/]  {what}{q}"


def context_used(m: dict) -> tuple[int, int]:
    live, eng = m.get("live") or {}, m.get("engine") or {}
    last = (m.get("requests") or [None])[0] or {}
    if live.get("state") not in (None, "idle", "unloaded"):
        used = (live.get("prompt_tokens") or 0) + (live.get("generated") or 0)
    else:
        used = (last.get("prompt_tokens") or 0) + (last.get("output_tokens") or 0)
    return used, eng.get("max_context") or 0


def engine_text(m: dict) -> str:
    eng, cc = m.get("engine") or {}, m.get("conversation_cache") or {}
    lines = [f"experts   {_f(eng.get('expert_slots'))} in VRAM ({(eng.get('expert_cache_mib') or 0) / 1024:.1f} GiB)"
             if eng.get("expert_slots") is not None else "experts   - (dense, or not reported)"]
    if eng.get("spec"):
        lines.append(f"drafts    up to {max(0, (eng.get('mtp_max') or eng.get('spec')) - 1)} per step")
    lines.append(f"images    {'on' if eng.get('images') else 'off'}")
    if cc.get("requests"):
        lines.append(f"conv cache {_f(cc.get('requests_reused'))} of {_f(cc.get('requests'))} requests reused "
                     f"({_f(cc.get('reused_tokens'))} tokens)"
                     + (f", {_f(cc.get('parked'))} / {_f(cc.get('slots'))} parked" if cc.get("enabled") else ""))
    t = m.get("totals") or {}
    if t.get("requests"):
        read = (t.get("prompt_tokens") or 0) - (t.get("reused") or 0)
        lines.append(f"[dim]since the start: {_f(t['requests'])} requests, {_f(read)} prompt tokens read, "
                     f"{_f(t.get('output_tokens'))} written"
                     + (f" at {t['output_tokens'] / (t['decode_ms'] / 1000):.1f} tok/s" if t.get("decode_ms") else "")
                     + "[/]")
    return "\n".join(lines)


def hardware_text(m: dict) -> str:
    hw, st = m.get("hardware") or {}, m.get("hardware_static") or {}
    lines = []
    for g in hw.get("gpus") or []:
        lines.append(f"GPU {g.get('index')}  {_f(g.get('util')):>3}%  VRAM {_gb(g.get('mem_used')):>5} GB  "
                     f"{_f(g.get('temp')):>3} °C" + (f"  {_f(g.get('power')):>3} W" if g.get("power") is not None else ""))
    lines.append(f"GPUs   {_f(hw.get('gpu_util'))}%  VRAM {_gb(hw.get('gpu_mem_used'))} / {_gb(hw.get('gpu_mem_total'))} GB"
                 f"  {_f(hw.get('gpu_power'))} W" + (f" of {_f(hw.get('gpu_power_limit'))}" if hw.get("gpu_power_limit") else ""))
    if hw.get("gpu_pcie_width"):
        lines.append(f"PCIe   Gen{hw.get('gpu_pcie_gen_max') or hw.get('gpu_pcie_gen')} x{hw.get('gpu_pcie_width')}"
                     f"  {_f(hw.get('gpu_pcie_rx_mb'))} MB/s to the GPU")
    lines.append(f"CPU    {_f(hw.get('cpu'))}%" + (f" of {st.get('threads')} threads" if st.get("threads") else ""))
    lines.append(f"RAM    {_gb(hw.get('ram_used'))} / {_gb(hw.get('ram_total'))} GB")
    lines.append(f"disk   read {_f(hw.get('disk_read_mb'))} MB/s, write {_f(hw.get('disk_write_mb'), 1)} MB/s")
    return "\n".join(lines)


def errors_text(e: dict | None) -> str:
    """The hardware errors since the server started (serve/hw_errors.py): red when any."""
    if not e:
        return "[dim]not reported by this server[/]"
    k, lines = e.get("kernel") or {}, []
    names = {"gpu": "GPU / VRAM", "cpu": "CPU", "ram": "RAM", "disk": "disk / SSD"}
    for kind in ("gpu", "cpu", "ram", "disk"):
        n = k.get(kind)
        lines.append(f"{names[kind]:<11}" + ("[dim]-[/]" if n is None else f"[b red]{n}[/]" if n else "[green]0[/]"))
    ram, vram = e.get("ecc_ram"), e.get("ecc_vram")
    lines.append("ECC RAM    " + ("[dim]no EDAC (non-ECC RAM)[/]" if ram is None else
                                  f"corrected {ram['corrected']}, uncorrected "
                                  + (f"[b red]{ram['uncorrected']}[/]" if ram["uncorrected"] else "0")))
    lines.append("ECC VRAM   " + ("[dim]no RAS counters on these cards[/]" if not vram else
                                  ", ".join(f"{c}: {v['corrected']} / [b]{v['uncorrected']}[/]" for c, v in vram.items())))
    if e.get("journal_error"):
        lines.append(f"[yellow]kernel log not readable: {e['journal_error']}[/]")
    for x in (e.get("last") or [])[-3:]:
        lines.append(f"[red]{x['kind']}[/] [dim]{escape(x['line'][:110])}[/]")
    return "\n".join(lines)


SERIES = (("tok_s", "decode tok/s"), ("gpu_util", "GPU %"), ("gpu_pcie_rx_mb", "PCIe MB/s to the GPU"),
          ("disk_read_mb", "disk read MB/s"), ("cpu", "CPU %"))


class MonitorApp(App):
    TITLE = "almond monitor"
    CSS = """
    #state { height: auto; padding: 0 1; }
    #ctxrow { height: 1; padding: 0 1; }
    #ctxlabel { width: 34; }
    #ctx { width: 1fr; }
    #top { height: auto; }
    .box { border: round $primary-darken-1; padding: 0 1; height: auto; width: 1fr; }
    #graphs { height: auto; }
    .graph { height: 4; width: 1fr; border: round $secondary-darken-2; padding: 0 1; }
    .graph Static { height: 1; }
    .graph Sparkline { height: 2; }
    #reqs { height: 1fr; border: round $primary-darken-1; }
    #idle { padding: 1 2; }
    """
    BINDINGS = [Binding("q", "quit", "Quit"), Binding("p", "pause", "Pause"), Binding("r", "refresh_now", "Refresh")]

    def __init__(self, api, sessions_text=None, interval: float = 1.0):
        super().__init__()
        self.api, self.sessions_text, self.interval, self.paused = api, sessions_text, interval, False
        self.last_sessions = 0.0

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("connecting...", id="state")
        with Horizontal(id="ctxrow"):
            yield Static("context", id="ctxlabel")
            yield ProgressBar(id="ctx", show_eta=False)
        with Horizontal(id="top"):
            yield Static("", id="engine", classes="box")
            yield Static("", id="hardware", classes="box")
            yield Static("", id="errors", classes="box")
        with Horizontal(id="graphs"):
            for key, label in SERIES:
                with Vertical(classes="graph"):
                    yield Static(label, id=f"l_{key}")
                    yield Sparkline([0.0], id=f"s_{key}", summary_function=max)
        t = DataTable(id="reqs", zebra_stripes=True, cursor_type="row")
        t.add_columns("time", "end", "prompt", "reused", "output", "prefill tok/s", "tok/s", "drafts ok", "VRAM hit",
                      "VRAM exp", "RAM exp", "file exp", "file MB", "secs")
        t.border_title = "requests"
        yield t
        yield Static("", id="sessions", classes="box")
        yield Footer()

    def on_mount(self):
        self.query_one("#engine").border_title = "engine"
        self.query_one("#hardware").border_title = "hardware"
        self.query_one("#errors").border_title = "hardware errors since the start"
        self.query_one("#sessions").border_title = "conversation caches on disk"
        self.set_interval(self.interval, self.tick)
        self.tick()

    def action_pause(self):
        self.paused = not self.paused
        self.sub_title = "paused" if self.paused else ""

    def action_refresh_now(self):
        self.tick(force=True)

    def tick(self, force=False):
        if self.paused and not force:
            return
        self.fetch()

    def fetch(self):
        self.run_worker(self._fetch, thread=True, exclusive=True, group="fetch")

    def _fetch(self):
        try:
            h = self.api.get("/health", timeout=3)
            if h.get("service") == "almond-router" and not h.get("loaded"):
                data = self.api.get("/v1/models", timeout=3).get("data") or []
                self.call_from_thread(self.show_idle, data)
                return
            m = self.api.get("/metrics", timeout=5)
            self.call_from_thread(self.show, m)
        except ERRORS as e:
            self.call_from_thread(self.show_error, str(e))

    def show_error(self, msg: str):
        self.query_one("#state", Static).update(Text(f"no answer: {msg}", style="red"))

    def show_idle(self, data: list):
        lines = ["[b]no model loaded[/] - the first request (or ./almond -m NAME) loads one"]
        for x in data:
            st = (x.get("status") or {}).get("value", "?")
            lines.append(f"  {x['id']:<40} {st:<9} context {x.get('max_context') or '?'}")
        self.query_one("#state", Static).update("\n".join(lines))
        self.query_one("#engine", Static).update("")
        self.query_one("#hardware", Static).update("")

    def show(self, m: dict):
        self.query_one("#state", Static).update(state_line(m, None))
        used, ctx = context_used(m)
        bar = self.query_one("#ctx", ProgressBar)
        bar.update(total=max(ctx, 1), progress=min(used, ctx) if ctx else 0)
        self.query_one("#ctxlabel", Static).update(f"context {_f(used)} / {_f(ctx)}" if ctx else "context -")
        self.query_one("#engine", Static).update(engine_text(m))
        self.query_one("#hardware", Static).update(hardware_text(m))
        self.query_one("#errors", Static).update(errors_text(m.get("errors")))
        hist, hw = m.get("history") or {}, m.get("hardware") or {}
        for key, label in SERIES:
            data = _hist(hist, key)
            self.query_one(f"#s_{key}", Sparkline).data = data
            now = hw.get(key) if key != "tok_s" else (m.get("live") or {}).get("tok_s")
            self.query_one(f"#l_{key}", Static).update(
                f"{label} [b]{_f(now, 1)}[/] [dim]max {_f(max(data), 1)}[/]")
        t = self.query_one("#reqs", DataTable)
        row = t.cursor_row
        t.clear()
        for r in m.get("requests") or []:
            hit = "-" if r.get("hit_rate") is None else f"{100 * r['hit_rate']:.0f}%"
            read, pms = r.get("prompt_read"), r.get("prompt_ms")
            pf = read / (pms / 1000) if read and pms else None
            off, acc = r.get("drafts_offered"), r.get("drafts_accepted")
            dr = f"{100 * acc / off:.0f}%" if off and acc is not None else "-"
            t.add_row(time.strftime("%H:%M:%S", time.localtime(r.get("time") or 0)), str(r.get("finish") or "-"),
                      _f(r.get("prompt_tokens")), _f(r.get("reused")), _f(r.get("output_tokens")), _f(pf, 0),
                      _f(r.get("decode_tok_s"), 1), dr, hit, _f(r.get("vram_hits")), _f(r.get("ram_blobs")), _f(r.get("file_blobs")),
                      _f(r.get("file_mb")), _f(r.get("duration_s"), 1))
        if t.row_count:
            t.move_cursor(row=min(row, t.row_count - 1))
        if self.sessions_text and time.time() - self.last_sessions > 10:     # a walk of the disk: not every second
            self.last_sessions = time.time()
            try:
                self.query_one("#sessions", Static).update(self.sessions_text() or "none")
            except OSError as e:
                self.query_one("#sessions", Static).update(str(e))


def run(api, sessions_text=None) -> int:
    MonitorApp(api, sessions_text).run()
    return 0
