#!/usr/bin/env python3
"""almond-tune Textual UI (core logic in almond_tune.py).

  ./almond-tune            launch the interactive TUI
  ./almond-tune audit ...  headless CLI (no Textual required)

Tabs:
  Audit    Hardware summary, status of all local/*-local.json configs, missing zero-loss packs, log diagnostics.
  Tune     Pick any model config (or a new custom JSON), select packs/cases, run Sweep or ABBA A/B with live logs,
           and apply verified winners to the config (+ sibling -vision.json).
  Reports  Browse saved sweep/ABBA JSON reports from local/tune/.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
from tools.tune import almond_tune as at  # noqa: E402

try:
    from rich.text import Text  # noqa: E402
    from textual import work  # noqa: E402
except ModuleNotFoundError:
    _venv_py = _ROOT / ".venv/bin/python"
    if _venv_py.exists() and os.path.abspath(sys.executable) != os.path.abspath(str(_venv_py)):
        os.execv(str(_venv_py), [str(_venv_py), *sys.argv])
    raise
from textual.app import App, ComposeResult  # noqa: E402
from textual.binding import Binding  # noqa: E402
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll  # noqa: E402
from textual.screen import ModalScreen  # noqa: E402
from textual.widgets import (  # noqa: E402
    Button,
    Checkbox,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    RichLog,
    Select,
    Static,
    TabbedContent,
    TabPane,
)


def _delta_text(pct: float) -> Text:
    color = "#4fd6be" if pct >= 10.0 else "#c3e88d" if pct >= 1.5 else "#ffb454" if pct >= -2.0 else "#ff5370"
    return Text(f"{pct:+6.1f}%", style=f"bold {color}")


class ConfirmApply(ModalScreen[bool]):
    CSS = """
    ConfirmApply { align: center middle; }
    #dlg { grid-size: 2; grid-gutter: 1 2; grid-rows: auto 3; padding: 1 2; width: 76; height: auto;
           border: thick #4fd6be; background: #24273a; }
    #msg { column-span: 2; }
    """

    def __init__(self, msg: str) -> None:
        super().__init__()
        self.msg = msg

    def compose(self) -> ComposeResult:
        with Grid(id="dlg"):
            yield Static(self.msg, id="msg")
            yield Button("Apply", variant="success", id="yes")
            yield Button("Cancel", variant="default", id="no")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")


class AlmondTuneApp(App):
    TITLE = "almond-tune"
    SUB_TITLE = "Zero-loss inference audit, sweep & ABBA A/B"
    BINDINGS = [
        Binding("r", "refresh_all", "Refresh"),
        Binding("1", "tab('tab-audit')", "Audit"),
        Binding("2", "tab('tab-tune')", "Tune"),
        Binding("3", "tab('tab-reports')", "Reports"),
        Binding("q", "quit", "Quit"),
    ]

    CSS = """
    Screen { background: #1e2030; color: #cad3f5; }
    #hw-banner { padding: 0 1; height: auto; background: #24273a; border: solid #363a4f; margin-bottom: 1; }
    #audit-table { height: 14; }
    #audit-detail { height: 1fr; border: solid #363a4f; padding: 1; background: #24273a; }
    .row { height: auto; margin-bottom: 1; align: left middle; }
    .row Label { padding: 1 1 0 0; color: #8aadf4; }
    #packs-box { height: auto; max-height: 12; border: solid #363a4f; padding: 0 1; background: #24273a; margin-bottom: 1; }
    #tune-log { height: 1fr; border: solid #363a4f; background: #181926; }
    #ab-table { height: 9; border: solid #363a4f; margin-top: 1; }
    #reports-table { height: 12; }
    #report-detail { height: 1fr; border: solid #363a4f; padding: 1; background: #24273a; }
    Button { margin-right: 1; }
    """

    def __init__(self) -> None:
        super().__init__()
        self.hw: at.HostHardware = at.probe_hardware()
        self.reports: List[Dict[str, Any]] = []
        self.config_paths: List[Path] = []
        self.selected_cfg_path: Optional[Path] = None
        self.pack_checkboxes: List[tuple[str, Checkbox]] = []
        self.active_proc: Optional[subprocess.Popen] = None
        self.last_ab_report: Optional[Dict[str, Any]] = None
        self.report_files: List[Path] = []

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("", id="hw-banner")
        with TabbedContent(id="tabs"):
            with TabPane("Audit", id="tab-audit"):
                yield DataTable(id="audit-table", cursor_type="row")
                with Horizontal(classes="row"):
                    yield Button("Refresh Audit", id="btn-refresh", variant="primary")
                    yield Button("Open Selected in Tune ->", id="btn-send-tune", variant="success")
                with VerticalScroll(id="audit-detail"):
                    yield Static("Select a model config above to inspect missing packs and log diagnostics.", id="audit-detail-text")

            with TabPane("Tune (Sweep / ABBA)", id="tab-tune"):
                with Horizontal(classes="row"):
                    yield Label("Config:")
                    yield Select([], id="cfg-select", allow_blank=True)
                    yield Input(placeholder="or path to custom config.json", id="cfg-custom")
                    yield Button("Load", id="btn-load-custom")
                yield VerticalScroll(id="packs-box")
                with Horizontal(classes="row"):
                    yield Label("Cases:")
                    yield Checkbox("short", value=True, id="case-short")
                    yield Checkbox("18k", value=True, id="case-18k")
                    yield Checkbox("64k", value=True, id="case-64k")
                    yield Checkbox("Greedy parity", value=True, id="opt-parity")
                    yield Checkbox("Also -vision", value=True, id="opt-vision")
                with Horizontal(classes="row"):
                    yield Button("Run Sweep", id="btn-sweep", variant="primary")
                    yield Button("Run 2-Round ABBA", id="btn-ab", variant="success")
                    yield Button("Stop", id="btn-stop", variant="error", disabled=True)
                    yield Button("Apply Selected Packs", id="btn-apply", variant="warning")
                yield RichLog(id="tune-log", highlight=True, markup=True)
                yield DataTable(id="ab-table")

            with TabPane("Reports", id="tab-reports"):
                yield DataTable(id="reports-table", cursor_type="row")
                with VerticalScroll(id="report-detail"):
                    yield Static("Select a saved report in local/tune/ to view its measurements.", id="report-detail-text")
        yield Footer()

    def on_mount(self) -> None:
        t = self.query_one("#audit-table", DataTable)
        t.add_columns("Config", "Model", "Engine", "GPUs", "Status", "Applied", "Missing", "Log Notes")
        abt = self.query_one("#ab-table", DataTable)
        abt.add_columns("Case", "Metric", "Base Avg", "Opt Avg", "Delta")
        rt = self.query_one("#reports-table", DataTable)
        rt.add_columns("File", "Type", "Cases", "Verdict")
        self.action_refresh_all()

    def action_tab(self, tab_id: str) -> None:
        self.query_one("#tabs", TabbedContent).active = tab_id

    def _discover_configs(self) -> List[Path]:
        local_dir = at.ROOT / "local"
        if not local_dir.exists():
            return []
        return sorted(
            p for p in local_dir.glob("*-local.json")
            if not p.name.startswith(".") and "test" not in p.name
        )

    def action_refresh_all(self) -> None:
        self.hw = at.probe_hardware()
        gpu_desc = ", ".join(
            f"GPU{g.index}({g.arch or g.card}, {g.vram_gib:.0f} GiB, PCIe x{g.pcie_width})"
            for g in self.hw.gpus
        ) or "none detected"
        asym = " [bold #ffb454][asymmetric PCIe][/]" if self.hw.asymmetric_pcie else ""
        self.query_one("#hw-banner", Static).update(
            f"[bold #8aadf4]Host:[/] {self.hw.phys_cores}c/{self.hw.logical_cpus}t ({self.hw.ccd_count} CCD)  |  "
            f"[bold #8aadf4]RAM:[/] {self.hw.ram_avail_gib:.1f}/{self.hw.ram_total_gib:.1f} GiB avail  |  "
            f"[bold #8aadf4]GPUs:[/] {gpu_desc}{asym}"
        )

        self.config_paths = self._discover_configs()
        self.reports = [at.audit_config(p, self.hw) for p in self.config_paths]

        t = self.query_one("#audit-table", DataTable)
        t.clear()
        for rep in self.reports:
            ok = not rep["missing_packs"] and not rep["anti_pattern_warnings"]
            st = Text("OPTIMIZED", style="bold #c3e88d") if ok else Text("OPPORTUNITIES", style="bold #ffb454")
            t.add_row(
                rep["config"],
                rep["model_name"],
                rep["engine"],
                str(rep["gpus"]),
                st,
                str(len(rep["applied_packs"])),
                str(len(rep["missing_packs"])),
                str(len(rep["log_findings"])),
            )

        sel = self.query_one("#cfg-select", Select)
        opts = [(f"{p.name} ({r['engine']})", str(p)) for p, r in zip(self.config_paths, self.reports)]
        sel.set_options(opts)
        if self.selected_cfg_path is None and self.config_paths:
            sel.value = str(self.config_paths[0])
            self._load_tune_config(self.config_paths[0])

        self._refresh_reports_tab()
        if self.reports:
            self._show_audit_detail(0)

    def _show_audit_detail(self, idx: int) -> None:
        if idx < 0 or idx >= len(self.reports):
            return
        rep = self.reports[idx]
        lines = [
            f"[bold #8aadf4]{rep['config']}[/] — model=[bold]{rep['model_name']}[/], engine=[bold]{rep['engine']}[/], gpu={rep['gpus']}",
        ]
        if rep["applied_packs"]:
            lines.append(f"[#c3e88d]Applied packs:[/] {', '.join(rep['applied_packs'])}")
        for mp in rep["missing_packs"]:
            lines.append(f"\n[bold #ffb454]+ Missing pack [{mp['id']}]:[/] {mp['title']}")
            lines.append(f"  [#8a93b8]Zero-loss:[/] {mp['zero_loss']}")
            for k, v in mp["diff"].get("env", {}).items():
                lines.append(f"    env  {k}={v}")
            for k, v in mp["diff"].get("arg_values", {}).items():
                lines.append(f"    arg  {k} {v}")
            for f in mp["diff"].get("arg_flags", []):
                lines.append(f"    flag {f}")
        for w in rep["anti_pattern_warnings"]:
            lines.append(f"\n[bold #ff5370]! {w}[/]")
        if rep["log_findings"]:
            lines.append("\n[bold #8aadf4]Recent engine log diagnostics:[/]")
            for lf in rep["log_findings"]:
                lines.append(f"  * {lf}")
        self.query_one("#audit-detail-text", Static).update("\n".join(lines))

    def _load_tune_config(self, cfg_path: Path) -> None:
        if not cfg_path.exists():
            self.query_one("#tune-log", RichLog).write(f"[#ff5370]Config not found: {cfg_path}[/]")
            return
        self.selected_cfg_path = cfg_path
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        engine = at.detect_engine(cfg)
        box = self.query_one("#packs-box", VerticalScroll)
        box.remove_children()
        self.pack_checkboxes = []
        packs = at.packs_for_engine(engine)
        if not packs:
            box.mount(Static(f"No registered packs for engine '{engine}'."))
            return
        for p in packs:
            ok, why = p.applicable(cfg, self.hw)
            missing = bool(p.missing_changes(cfg))
            tag = "[missing]" if (ok and missing) else "[applied]" if ok else f"[skipped: {why}]"
            cb = Checkbox(f"{p.id} {tag} — {p.title}", value=(ok and missing), disabled=not ok)
            self.pack_checkboxes.append((p.id, cb))
            box.mount(cb)

    def _selected_pack_ids(self) -> List[str]:
        return [pid for pid, cb in self.pack_checkboxes if cb.value and not cb.disabled]

    def _selected_cases(self) -> List[str]:
        out = []
        for name in ("short", "18k", "64k"):
            if self.query_one(f"#case-{name}", Checkbox).value:
                out.append(name)
        return out or ["short", "18k"]

    def _refresh_reports_tab(self) -> None:
        tune_dir = at.ROOT / "local/tune"
        rt = self.query_one("#reports-table", DataTable)
        rt.clear()
        self.report_files = sorted(tune_dir.glob("*.json"), reverse=True) if tune_dir.exists() else []
        for rf in self.report_files:
            try:
                d = json.loads(rf.read_text(encoding="utf-8"))
            except Exception:
                continue
            kind = "ABBA" if "verdict" in d else "Sweep"
            cases = ",".join(d.get("cases", []))
            if "verdict" in d:
                v = Text("PROMOTE", style="bold #c3e88d") if d["verdict"] else Text("KEEP BASE", style="bold #ff5370")
            else:
                v = Text(f"{len(d.get('runs', {}))} runs", style="#8aadf4")
            rt.add_row(rf.name, kind, cases, v)

    def _show_report_detail(self, idx: int) -> None:
        if idx < 0 or idx >= len(self.report_files):
            return
        rf = self.report_files[idx]
        d = json.loads(rf.read_text(encoding="utf-8"))
        lines = [f"[bold #8aadf4]{rf.name}[/] — {d.get('config', '')}"]
        if "summary" in d:
            lines.append(f"Packs: {', '.join(d.get('packs', []))}")
            lines.append(f"Parity OK: {d.get('parity_ok')}  |  Verdict: {'PROMOTE' if d.get('verdict') else 'KEEP BASELINE'}\n")
            for row in d["summary"]:
                lines.append(
                    f"  {row['case']:5s} {row['metric']:11s}  "
                    f"base={row['base_avg']:7.1f}  opt={row['opt_avg']:7.1f}  delta={row['delta_pct']:+6.1f}%"
                )
        elif "runs" in d:
            for tag, cases_map in d["runs"].items():
                lines.append(f"\n[bold]{tag}[/]:")
                for c, m in cases_map.items():
                    lines.append(f"  {c:5s}  prefill={m.get('prefill_tps', 0):7.1f} tok/s  decode={m.get('decode_tps', 0):6.1f} tok/s")
        self.query_one("#report-detail-text", Static).update("\n".join(lines))

    # --- Event handlers ---

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "audit-table":
            self._show_audit_detail(event.cursor_row)
        elif event.data_table.id == "reports-table":
            self._show_report_detail(event.cursor_row)

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "cfg-select" and isinstance(event.value, str) and event.value:
            self._load_tune_config(Path(event.value))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-refresh":
            self.action_refresh_all()
        elif bid == "btn-send-tune":
            row = self.query_one("#audit-table", DataTable).cursor_row
            if 0 <= row < len(self.config_paths):
                p = self.config_paths[row]
                self._load_tune_config(p)
                self.query_one("#cfg-select", Select).value = str(p)
                self.action_tab("tab-tune")
        elif bid == "btn-load-custom":
            raw = self.query_one("#cfg-custom", Input).value.strip()
            if raw:
                p = Path(raw)
                if not p.is_absolute():
                    p = at.ROOT / p
                self._load_tune_config(p)
        elif bid == "btn-sweep":
            self._start_job("sweep")
        elif bid == "btn-ab":
            self._start_job("ab")
        elif bid == "btn-stop":
            self._stop_job()
        elif bid == "btn-apply":
            self._prompt_apply()

    def _set_running(self, running: bool) -> None:
        self.query_one("#btn-sweep", Button).disabled = running
        self.query_one("#btn-ab", Button).disabled = running
        self.query_one("#btn-stop", Button).disabled = not running

    def _stop_job(self) -> None:
        if self.active_proc and self.active_proc.poll() is None:
            try:
                self.active_proc.send_signal(signal.SIGINT)
            except Exception:
                self.active_proc.kill()
        subprocess.run([str(at.ROOT / "stop.sh")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        self.query_one("#tune-log", RichLog).write("[bold #ff5370]Stop requested.[/]")

    def _start_job(self, mode: str) -> None:
        if self.selected_cfg_path is None:
            self.query_one("#tune-log", RichLog).write("[#ff5370]Select a config first.[/]")
            return
        packs = self._selected_pack_ids()
        if not packs:
            self.query_one("#tune-log", RichLog).write("[#ffb454]Check at least one optimization pack.[/]")
            return
        cases = ",".join(self._selected_cases())
        py = str(at.ROOT / ".venv/bin/python") if (at.ROOT / ".venv/bin/python").exists() else sys.executable
        cmd = [py, str(at.ROOT / "tools/tune/almond_tune.py"), mode, str(self.selected_cfg_path),
               "--only", cases, "--packs", ",".join(packs)]
        if mode == "ab":
            cmd.extend(["--rounds", "2"])
            if self.query_one("#opt-parity", Checkbox).value:
                cmd.append("--parity")
        self._set_running(True)
        self.query_one("#ab-table", DataTable).clear()
        self.query_one("#tune-log", RichLog).write(f"\n[bold #4fd6be]$ {' '.join(cmd)}[/]")
        self._run_worker(cmd)

    @work(thread=True)
    def _run_worker(self, cmd: List[str]) -> None:
        proc = subprocess.Popen(
            cmd,
            cwd=str(at.ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.active_proc = proc
        report_file: Optional[Path] = None
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = line.rstrip("\n")
            self.call_from_thread(self.query_one("#tune-log", RichLog).write, clean)
            if "Saved A/B report to " in clean:
                report_file = Path(clean.split("Saved A/B report to ", 1)[1].strip())
        rc = proc.wait()
        self.active_proc = None
        self.call_from_thread(self._on_job_done, rc, report_file)

    def _on_job_done(self, rc: int, report_file: Optional[Path]) -> None:
        self._set_running(False)
        color = "#c3e88d" if rc == 0 else "#ff5370"
        self.query_one("#tune-log", RichLog).write(f"[bold {color}]Finished with exit code {rc}.[/]")
        if report_file and report_file.exists():
            d = json.loads(report_file.read_text(encoding="utf-8"))
            self.last_ab_report = d
            abt = self.query_one("#ab-table", DataTable)
            abt.clear()
            for row in d.get("summary", []):
                abt.add_row(
                    row["case"],
                    row["metric"],
                    f"{row['base_avg']:.1f}",
                    f"{row['opt_avg']:.1f}",
                    _delta_text(row["delta_pct"]),
                )
        self._refresh_reports_tab()

    def _prompt_apply(self) -> None:
        if self.selected_cfg_path is None:
            return
        packs = self._selected_pack_ids()
        if not packs:
            self.query_one("#tune-log", RichLog).write("[#ffb454]No packs checked to apply.[/]")
            return
        with_vis = self.query_one("#opt-vision", Checkbox).value
        vis = self.selected_cfg_path.with_name(self.selected_cfg_path.stem + "-vision.json")
        extra = f"\nAlso updates sibling: {vis.name}" if (with_vis and vis.exists()) else ""
        msg = (
            f"Apply zero-loss packs {packs} to:\n  {self.selected_cfg_path.name}{extra}\n\n"
            f"(Tip: run 2-Round ABBA first to verify wins on your hardware.)"
        )

        def _done(confirmed: bool) -> None:
            if not confirmed or self.selected_cfg_path is None:
                return
            cfg = json.loads(self.selected_cfg_path.read_text(encoding="utf-8"))
            engine = at.detect_engine(cfg)
            by_id = {p.id: p for p in at.packs_for_engine(engine)}
            chosen = [by_id[i] for i in packs if i in by_id]
            self.selected_cfg_path.write_text(json.dumps(at.apply_packs_to_cfg(cfg, chosen), indent=2) + "\n", encoding="utf-8")
            self.query_one("#tune-log", RichLog).write(f"[bold #c3e88d]Applied {packs} to {self.selected_cfg_path.name}[/]")
            if with_vis and vis.exists():
                vcfg = json.loads(vis.read_text(encoding="utf-8"))
                vis.write_text(json.dumps(at.apply_packs_to_cfg(vcfg, chosen), indent=2) + "\n", encoding="utf-8")
                self.query_one("#tune-log", RichLog).write(f"[bold #c3e88d]Applied {packs} to {vis.name}[/]")
            self.action_refresh_all()
            self._load_tune_config(self.selected_cfg_path)

        self.push_screen(ConfirmApply(msg), _done)


def main() -> int:
    AlmondTuneApp().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
