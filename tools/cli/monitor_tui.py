"""./almond --monitor in a terminal: the server's /metrics as a Textual app (panels, a minute of history per series,
the requests in a table).  It reads what monitor_text reads and nothing more; --monitor --plain, or an output that is
not a terminal, keeps the old text refreshed every second."""
import http.client
import time

from rich.markup import escape
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import DataTable, Footer, Header, ProgressBar, Sparkline, Static

ERRORS = (OSError, RuntimeError, ValueError, http.client.HTTPException)


def _f(x, nd=0):
    if x is None:
        return "-"
    return f"{x:.{0 if abs(x) >= 1000 else nd}f}"   # 7303 not 7303.4, no thousands comma: "." is only ever a decimal point


def _bytes(b, unit: str = "", nd: int = 1) -> str:
    if b is None:
        return "-"
    v = float(b)
    if v < 0:
        return "-" + _bytes(-v, unit, nd)
    if v < 1e3:
        return f"{v:.0f} B{unit}"
    for div, suf in ((1e9, "GB"), (1e6, "MB"), (1e3, "KB")):
        if v >= div:
            x = v / div
            dec = 0 if x >= 100 else nd
            return f"{x:.{dec}f} {suf}{unit}"
    return f"{v:.0f} B{unit}"


def _rate(mb, compact: bool = False) -> str:
    if mb is None:
        return "-"
    return _bytes(float(mb) * 1e6, "" if compact else "/s", nd=0 if compact else 1)


def _gb(b):
    return "-" if b is None else f"{b / (1024 ** 3):.1f}"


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
             if eng.get("expert_slots") is not None else "experts   - (not reported by this engine)"]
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


def pcie_text(p: dict | None, color: bool = True) -> str:
    """A card's link to the CPU (serve/telemetry.py pcie_link): "PCIe 4.0 x16", red with its best when it trained
    lower (a reboot left card 0 at PCIe 1.0 on 2026-12-13: every decode at half speed)."""
    if not p:
        return ""
    t = f"PCIe {p.get('gen')}.0 x{p.get('width')}"
    if p.get("degraded"):
        t += f" (below its {p.get('max_gen')}.0 x{p.get('max_width')})"
        return f"[bold red]{t}[/]" if color else t
    return t


def power_tune_text(pt: dict | None, color: bool = True) -> str:
    """Live power-tune line from telemetry (serve/telemetry.py power_tune_state)."""
    if not isinstance(pt, dict):
        return ""
    mode = pt.get("mode") or "unknown"
    details = []
    apst = pt.get("nvme_apst_us")
    if apst is not None:
        details.append("APST off" if apst == 0 else "APST on")
    if pt.get("c3_off") is not None:
        details.append("C3 off" if pt["c3_off"] else "C3 on")
    if pt.get("governor"):
        details.append(pt["governor"])
    suffix = f" ({', '.join(details)})" if details else ""
    if color:
        col = {"full": "yellow", "cpu": "cyan", "off": "green", "nvme": "yellow", "partial": "yellow"}.get(mode, "dim")
        return f"PTune  [{col}]{mode}[/]{suffix}"
    return f"PTune  {mode}{suffix}"


def hardware_text(m: dict) -> str:
    hw, st = m.get("hardware") or {}, m.get("hardware_static") or {}
    lines = []
    h2d = hw.get("gpu_h2d_mb") or []
    for i, g in enumerate(hw.get("gpus") or []):
        lines.append(f"GPU {g.get('index')}  {_f(g.get('util')):>3}%  VRAM {_gb(g.get('mem_used')):>5} GiB  "
                     f"{_f(g.get('temp')):>3} °C" + (f"  {_f(g.get('power')):>3} W" if g.get("power") is not None else "")
                     + (f"  {pcie_text(g.get('pcie'))}" if g.get("pcie") else "")
                     + (f"  H2D {_rate(h2d[i])}" if i < len(h2d) else ""))
    if not hw.get("gpus") and hw.get("gpu_pcie"):
        lines.append(f"GPU    {pcie_text(hw.get('gpu_pcie'))}")
    lines.append(f"GPUs   {_f(hw.get('gpu_util'))}%  VRAM {_gb(hw.get('gpu_mem_used'))} / {_gb(hw.get('gpu_mem_total'))} GiB"
                 f"  {_f(hw.get('gpu_power'))} W" + (f" of {_f(hw.get('gpu_power_limit'))}" if hw.get("gpu_power_limit") else ""))
    if hw.get("gpu_pcie_width"):
        lines.append(f"PCIe   Gen{hw.get('gpu_pcie_gen_max') or hw.get('gpu_pcie_gen')} x{hw.get('gpu_pcie_width')}"
                     f"  {_rate(hw.get('gpu_pcie_rx_mb'))} to the GPU"
                     + (f" ({hw['pcie_source']})" if hw.get("pcie_source") else ""))
    lines.append(f"CPU    {_f(hw.get('cpu'))}%" + (f" of {st.get('threads')} threads" if st.get("threads") else ""))
    lines.append(f"RAM    {_gb(hw.get('ram_used'))} / {_gb(hw.get('ram_total'))} GiB")
    lines.append(f"Disk   read {_rate(hw.get('disk_read_mb'))}, write {_rate(hw.get('disk_write_mb'))}")
    pt_line = power_tune_text(hw.get("power_tune"))
    if pt_line:
        lines.append(pt_line)
    return "\n".join(lines)


def errors_text(e: dict | None, reqs: list | None = None) -> str:
    """The hardware errors since the server started (serve/hw_errors.py), NaN counter, GPU OC/UV, and drafter status."""
    if not e:
        return "[dim]not reported by this server[/]"
    k, lines = e.get("kernel") or {}, []
    names = {"gpu": "GPU / VRAM", "cpu": "CPU", "ram": "RAM", "disk": "Disk / SSD"}
    for kind in ("gpu", "cpu", "ram", "disk"):
        n = k.get(kind)
        lines.append(f"{names[kind]:<11}" + ("[dim]-[/]" if n is None else f"[b red]{n}[/]" if n else "[green]0[/]"))
    nan_n = e.get("nan")
    lines.append("NaN / inf  " + ("[dim]-[/]" if nan_n is None else f"[b red]{nan_n}[/]" if nan_n else "[green]0[/]"))
    ram, vram = e.get("ecc_ram"), e.get("ecc_vram")
    lines.append("ECC RAM    " + ("[dim]no EDAC (non-ECC RAM)[/]" if ram is None else
                                  f"corrected {ram['corrected']}, uncorrected "
                                  + (f"[b red]{ram['uncorrected']}[/]" if ram["uncorrected"] else "0")))
    lines.append("ECC VRAM   " + ("[dim]no RAS counters on these cards[/]" if not vram else
                                  ", ".join(f"{c}: {v['corrected']} / [b]{v['uncorrected']}[/]" for c, v in vram.items())))
    od = e.get("gpu_od") or {}
    for i, (c, v) in enumerate(sorted(od.items())):
        voff = v.get("vddgfx_offset_mv")
        sclk, mclk = v.get("sclk_max_mhz"), v.get("mclk_max_mhz")
        label = "GPU OC/UV  " if i == 0 else "           "
        vtxt = f"{voff:+4d} mV" if voff else "   0 mV"
        clk = f"{sclk}/{mclk}" if sclk and mclk else (f"SCLK {sclk}" if sclk else f"MCLK {mclk}" if mclk else "")
        has_uv = voff is not None and voff != 0
        tag = "yellow" if has_uv else "dim"
        note = " (UV)" if has_uv else ""
        lines.append(f"{label}[{tag}]{escape(f'{c}: {vtxt} {clk}{note}'.rstrip())}[/]")
    # Detect collapsed speculative drafter (0/N accepted across recent requests, e.g. NaN poisoning DFlash2 ring).
    streak, last_off = 0, 0
    for r in reqs or []:
        off, acc = r.get("drafts_offered"), r.get("drafts_accepted")
        if off is None or acc is None or off < 100:
            continue
        if acc == 0:
            if streak == 0:
                last_off = int(off)
            streak += 1
        else:
            break
    if streak:
        hint = " (possible NaN / OC-UV)" if streak >= 2 else ""
        lines.append(f"drafter    [b red]0/{last_off} ({streak} req{'s' if streak != 1 else ''})[/]"
                     + (f"[yellow]{hint}[/]" if hint else ""))
    if e.get("journal_error"):
        lines.append(f"[yellow]kernel log not readable: {e['journal_error']}[/]")
    for x in (e.get("last") or [])[-3:]:
        lines.append(f"[red]{x['kind']}[/] [dim]{escape(x['line'][:110])}[/]")
    return "\n".join(lines)


def _sub(a: list, b: list | None) -> list:
    return [x - y for x, y in zip(a, b)] if b and len(b) == len(a) else list(a)


COLORS = {"vram": (40, 200, 90), "peer": (60, 170, 220), "ram": (235, 150, 40), "file": (220, 50, 60),
          "disk": (220, 50, 60), "cpu": (190, 80, 220)}
NAMES = {"vram": "VRAM", "peer": "other card's VRAM", "ram": "RAM", "file": "file / SSD", "disk": "Disk / SSD",
         "cpu": "CPU"}
ON_CARD = ("vram", "peer")


def expert_map_text(mp: dict | None, prev: dict | None, width: int) -> Text:
    """The engine's expert map (ALMOND_EXPERT_MAP): one row per layer, each cell a group of experts in the colour of
    the source most of its routes were served from, brighter the more it was routed to; `prev` given: only what came
    since then."""
    if not mp or not mp.get("layers"):
        return Text.from_markup(
            "[dim]no expert map: the engine writes one with ALMOND_EXPERT_MAP set (its config's \"env\", e.g. "
            "\"ALMOND_EXPERT_MAP\": \"local/expert-map.json\"), after each request (hy4, GLM, Qwen, DeepSeek; a dense model - Qwen3.8-27B / Muse Glimmer - has no experts)[/]")
    import math
    srcs = mp.get("sources") or ["vram", "ram"]
    pl = {x["layer"]: x for x in (prev or {}).get("layers") or []}
    ne = int(mp.get("experts") or 512)
    group = 1
    while ne / group > max(16, width - 34):
        group *= 2
    rows, peak, tot = [], 1, {k: 0 for k in srcs}
    for L in mp["layers"]:
        P = pl.get(L["layer"]) or {}
        per = {k: _sub(L.get(k) or [0] * ne, P.get(k)) for k in srcs}
        for k in srcs:
            tot[k] += sum(per[k])
        cells = []
        for i in range(0, ne, group):
            c = {k: sum(per[k][i:i + group]) for k in srcs}
            cells.append(c)
            peak = max(peak, sum(c.values()))
        rows.append((L, per, cells))
    out = Text()
    all_ = sum(tot.values())
    out.append(f"{'since the last request' if prev else 'since the start'}: {all_} routes - "
               + ", ".join(f"{NAMES.get(k, k)} {100 * tot[k] / max(1, all_):.1f}%" for k in srcs)
               + f"; a cell = {group} experts\n", style="bold")
    out.append("layer card resident on-card% ", style="dim")
    for k in srcs:
        out.append("█", style="rgb({},{},{})".format(*COLORS.get(k, (200, 200, 200))))
        out.append(f" {NAMES.get(k, k)}  ", style="dim")
    out.append("(brighter: routed to more)\n", style="dim")
    for L, per, cells in rows:
        on = sum(sum(per[k]) for k in srcs if k in ON_CARD)
        t = sum(sum(v) for v in per.values())
        res = L.get("resident") or ""
        pct = f"{100 * on / t:9.1f}" if t else "        -"
        card = L.get("card", -1)
        out.append(f"{L['layer']:>5} {card if card is not None and card >= 0 else '-':>4} "
                   f"{res.count('1') if res else '-':>8} {pct} ",
                   style="" if not t or on / t > .9 else "yellow")
        for c in cells:
            n = sum(c.values())
            if not n:
                out.append("·", style="rgb(70,70,70)")
                continue
            k = .25 + .75 * math.log1p(n) / math.log1p(peak)
            r, g, b = COLORS.get(max(c, key=c.get), (200, 200, 200))
            out.append("█", style=f"rgb({int(r * k)},{int(g * k)},{int(b * k)})")
        out.append("\n")
    hot = []
    for L, per, _ in rows:
        off = [sum(per[k][e] for k in srcs if k not in ON_CARD) for e in range(ne)]
        hot += [(n, L["layer"], e) for e, n in enumerate(off) if n]
    hot.sort(reverse=True)
    if hot:
        out.append("most routed to from off the cards: ", style="bold")
        out.append(", ".join(f"L{l}/e{e} {n}" for n, l, e in hot[:12]) + "\n")
    return out


SERIES = (("prefill_tok_s_mean", "prefill tok/s"), ("tok_s", "decode tok/s"), ("gpu_util", "GPU %"), ("gpu_pcie_rx_mb", "PCIe to GPU"),
          ("disk_read_mb", "Disk read"), ("cpu", "CPU %"))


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
    #experts { height: 1fr; border: round $primary-darken-1; display: none; }
    #experts.on { display: block; }
    #reqs.off { display: none; }
    """
    BINDINGS = [Binding("q", "quit", "Quit"), Binding("p", "pause", "Pause"), Binding("r", "refresh_now", "Refresh"),
                Binding("e", "experts", "Experts / requests"), Binding("c", "since", "Since start / last request")]

    def __init__(self, api, sessions_text=None, interval: float = 1.0):
        super().__init__()
        self.api, self.sessions_text, self.interval, self.paused = api, sessions_text, interval, False
        self.last_sessions = 0.0
        self.map_prev = self.map_cur = None          # the expert map before the last one, and the last one
        self.map_since_start = True
        self.last_map = None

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
                      "VRAM exp", "RAM exp", "file exp", "file", "secs")
        t.border_title = "requests"
        yield t
        with VerticalScroll(id="experts"):
            yield Static("", id="expmap")
        yield Static("", id="sessions", classes="box")
        yield Footer()

    def on_mount(self):
        self.query_one("#engine").border_title = "engine"
        self.query_one("#hardware").border_title = "hardware"
        self.query_one("#errors").border_title = "hardware errors since the start"
        self.query_one("#sessions").border_title = "conversation caches on disk"
        self.query_one("#experts").border_title = "experts: where each layer's routes were served from (e)"
        self.set_interval(self.interval, self.tick)
        self.tick()

    def action_pause(self):
        self.paused = not self.paused
        self.sub_title = "paused" if self.paused else ""

    def action_experts(self):
        on = not self.query_one("#experts").has_class("on")
        self.query_one("#experts").set_class(on, "on")
        self.query_one("#reqs").set_class(on, "off")
        self.draw_map()

    def action_since(self):
        self.map_since_start = not self.map_since_start
        self.draw_map()

    def draw_map(self):
        if not self.query_one("#experts").has_class("on"):
            return
        prev = None if self.map_since_start else self.map_prev
        self.query_one("#expmap", Static).update(
            expert_map_text(self.map_cur, prev, self.query_one("#experts").size.width or self.size.width))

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
        self.query_one("#errors", Static).update(errors_text(m.get("errors"), m.get("requests")))
        hist, hw = m.get("history") or {}, m.get("hardware") or {}
        for key, label in SERIES:
            data = _hist(hist, key)
            self.query_one(f"#s_{key}", Sparkline).data = data
            now = (m.get("live") or {}).get(key) if key in ("tok_s", "prefill_tok_s_mean") else hw.get(key)
            if key == "gpu_pcie_rx_mb" and hw.get("pcie_source"):
                label = "H2D"              # the engine's own count (pcie_source); auto-scaled B/KB/MB/GB/s
                per = hw.get("gpu_h2d_mb") or []
                if len(per) > 1:           # each card's share after the total
                    now = hw.get(key)
                    self.query_one(f"#l_{key}", Static).update(
                        f"{label} [b]{_rate(now)}[/] [dim]" + " ".join(f"{j}:{_rate(x, compact=True)}" for j, x in enumerate(per)) + "[/]")
                    continue
            if key in ("gpu_pcie_rx_mb", "disk_read_mb"):
                self.query_one(f"#l_{key}", Static).update(
                    f"{label} [b]{_rate(now)}[/] [dim]max {_rate(max(data))}[/]")
                continue
            self.query_one(f"#l_{key}", Static).update(
                f"{label} [b]{_f(now, 1)}[/] [dim]max {_f(max(data), 1)}[/]")
        t = self.query_one("#reqs", DataTable)
        row = t.cursor_row
        t.clear()
        for r in m.get("requests") or []:
            hit = "-" if r.get("hit_rate") is None else f"{100 * r['hit_rate']:.0f}%"
            read, pms = r.get("prompt_read"), r.get("prompt_ms")
            if read is None and r.get("prompt_tokens") is not None:   # an engine that does not say: what was not reused
                read = r["prompt_tokens"] - (r.get("reused") or 0)
            pf = read / (pms / 1000) if read and pms else None
            off, acc = r.get("drafts_offered"), r.get("drafts_accepted")
            dr = f"{100 * acc / off:.0f}%" if off and acc is not None else "-"
            t.add_row(time.strftime("%H:%M:%S", time.localtime(r.get("time") or 0)), str(r.get("finish") or "-"),
                      _f(r.get("prompt_tokens")), _f(r.get("reused")), _f(r.get("output_tokens")), _f(pf, 0),
                      _f(r.get("decode_tok_s"), 1), dr, hit, _f(r.get("vram_hits")), _f(r.get("ram_blobs")), _f(r.get("file_blobs")),
                      _bytes(r["file_mb"] * 1e6) if r.get("file_mb") is not None else "-", _f(r.get("duration_s"), 1))
        if t.row_count:
            t.move_cursor(row=min(row, t.row_count - 1))
        mp = m.get("expert_map")
        sig = lambda x: sum(sum(v) for L in (x or {}).get("layers") or [] for v in L.values() if isinstance(v, list))
        if mp and sig(mp) != sig(self.map_cur):
            self.map_prev, self.map_cur = self.map_cur, mp
        elif not mp:
            self.map_prev = self.map_cur = None
        self.draw_map()
        if self.sessions_text and time.time() - self.last_sessions > 10:     # a walk of the disk: not every second
            self.last_sessions = time.time()
            try:
                self.query_one("#sessions", Static).update(self.sessions_text() or "none")
            except OSError as e:
                self.query_one("#sessions", Static).update(str(e))


def run(api, sessions_text=None) -> int:
    MonitorApp(api, sessions_text).run()
    return 0
