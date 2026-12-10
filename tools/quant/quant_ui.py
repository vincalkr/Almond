#!/usr/bin/env python3
"""almond-quant: Textual UI for per-layer quantization recipes (core in quant_core.py, the work by llama-quantize).

  ./almond-quant [SRC.gguf] [--recipe local/quant/recipes/NAME.json]

Left: the source model, the recipe (preset, base type, imatrix) and its rules - a rule gives tensor kinds and/or
families (attn, ffn, experts, shared, token_embd, output) in a range of layers one type; later rules win.
Right: Layers (one row per layer, one column per kind, the type each tensor gets: click a cell to start a rule from
it), Tensors (every tensor: source type, result, size, which rule), Quantize (imatrix and the GGUF, with the log).
The plan is checked by llama-quantize --dry-run on every change, so sizes and types are the ones it will write.
docs/QUANT.md.
"""
import argparse
import copy
import glob
import os
import re
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quant_core as qc  # noqa: E402
import almond_target as at  # noqa: E402
import engine_types as es  # noqa: E402

from rich.text import Text  # noqa: E402
from textual import work  # noqa: E402
from textual.app import App, ComposeResult  # noqa: E402
from textual.binding import Binding  # noqa: E402
from textual.containers import Horizontal, Vertical, VerticalScroll  # noqa: E402
from textual.screen import ModalScreen  # noqa: E402
from textual.widgets.option_list import Option  # noqa: E402
from textual.widgets import (Button, Checkbox, DataTable, Footer, Header, Input, Label, OptionList,  # noqa: E402
                             ProgressBar, RichLog, Select, SelectionList, Static, TabbedContent, TabPane)

GROUPS = ["attn", "ffn", "experts", "shared", "token_embd", "output", "other"]


def type_color(t):
    if t in ("F32", "F16", "BF16"):
        return "#8a93b8"
    try:
        b = qc.bpw(t)
    except KeyError:
        return "#8a93b8"
    return ("#ff5370" if b < 2.6 else "#ff9e64" if b < 3.6 else "#ffb454" if b < 4.6 else "#c3e88d" if b < 5.6
            else "#4fd6be" if b < 7 else "#82aaff")


def ranges(layers):
    """[0, 1, 2, 4, 5, 6, 40] -> "0-2,4-6,40" (the Layers field's syntax)"""
    out, i = [], 0
    while i < len(layers):
        j = i
        while j + 1 < len(layers) and layers[j + 1] == layers[j] + 1:
            j += 1
        out.append(str(layers[i]) if i == j else f"{layers[i]}-{layers[j]}")
        i = j + 1
    return ",".join(out)


def nice_kind(k):
    """ffn_down_exps -> "experts down", attn_qkv_gate -> "attn qkv_gate": the column names"""
    for a, b in (("ffn_", ""), ("_exps", " (experts)"), ("_shexp", " (shared)"), ("attn_", "attn "),
                 ("ssm_", "ssm "), ("indexer.", "indexer "), ("nextn.", "mtp "), ("_inp", " in")):
        k = k.replace(a, b)
    return k


def short(t):
    return t.replace("IQ", "i").replace("_XXS", "xxs").replace("_XS", "xs").replace("_S", "s").replace("_M", "m") \
        .replace("_NL", "nl").replace("_K", "k").replace("_0", "_0").lower()


REMOVE = "__remove__"     # the type menu's "remove the rule" entry


class TypePick(ModalScreen):
    """The type menu of a Layers cell or column: dismisses with the type picked, or None."""
    BINDINGS = [Binding("escape", "cancel", "Cancel")]
    DEFAULT_CSS = """
    TypePick { align: center middle; }
    TypePick > Vertical { width: 84; height: auto; max-height: 90%; border: round #9d8cff; background: #1a1c27;
                          padding: 0 1; }
    TypePick OptionList { height: auto; max-height: 30; }
    TypePick .hint { color: #8a93b8; }
    """

    def __init__(self, title, options, current=None):
        super().__init__()
        self.title_text, self.options, self.current = title, options, current

    def compose(self):
        with Vertical():
            yield Static(self.title_text)
            ol = OptionList(*[Option(label, id=ty, disabled=False) for ty, label in self.options])
            yield ol
            yield Static("Enter picks, Esc cancels. The pick becomes a rule (Rules, left).", classes="hint")

    def on_mount(self):
        ol = self.query_one(OptionList)
        ids = [ty for ty, _ in self.options]
        ol.highlighted = ids.index(self.current) if self.current in ids else 0
        ol.focus()

    def on_option_list_option_selected(self, ev):
        self.dismiss(ev.option.id)

    def action_cancel(self):
        self.dismiss(None)


class QuantApp(App):
    TITLE = "almond-quant"
    CSS = """
    Screen { background: #1a1c27; }
    #found { width: 1fr; }
    #rescan { width: 10; min-width: 10; }
    #side { width: 60; padding: 0 1; border-right: tall #3a3f58; }
    #side Label { margin-top: 1; color: #9d8cff; text-style: bold; }
    .row { height: 3; }
    .row Button { width: 1fr; min-width: 6; }
    .row Input { width: 1fr; }
    #kinds { height: 10; }
    #rules { height: 10; }
    #info { color: #c0caf5; }
    #sum { height: auto; padding: 0 1; border: round #3a3f58; margin: 0 1; }
    #status { height: 1; padding: 0 1; color: #c3e88d; }
    #log { height: 1fr; border: round #3a3f58; }
    #qside { height: auto; padding: 0 1; }
    #qside Label { color: #9d8cff; text-style: bold; margin-top: 1; }
    DataTable { height: 1fr; }
    #matnote { height: auto; padding: 0 1; }
    #expand { height: auto; border: none; padding: 0 1; }
    """
    BINDINGS = [Binding("q", "quit", "Quit"), Binding("ctrl+s", "save", "Save recipe"),
                Binding("a", "add_rule", "Add rule"), Binding("delete", "del_rule", "Delete rule"),
                Binding("ctrl+up", "move(-1)", "Rule up"), Binding("ctrl+down", "move(1)", "Rule down"),
                Binding("g", "quantize", "Make the GGUF"), Binding("x", "stop", "Stop"),
                Binding("ctrl+z", "undo", "Undo"), Binding("f", "fix_holes", "Fix imatrix gaps", show=False)]

    def __init__(self, src, recipe):
        super().__init__()
        self.src0, self.recipe = src, recipe or qc.new_recipe()
        self.recipe_given = recipe is not None   # a recipe from --recipe is the user's: never changed on load
        self.history = []       # the recipe before each change of its rules (ctrl+z)
        self.model = None
        self.plan, self.dry, self.dry_err = [], None, None
        self.busy = False
        self.stop_flag = threading.Event()
        self.matrix_cols = []

    # --- layout --------------------------------------------------------------------------------------------------
    def compose(self) -> ComposeResult:
        types = [(t, t) for t in qc.TYPES]
        yield Header()
        with Horizontal():
            with VerticalScroll(id="side"):
                yield Label("Source model (F16/BF16/Q8_0 GGUF, first shard)")
                with Horizontal(classes="row"):
                    yield Select([], prompt="downloaded in models/", id="found")
                    yield Button("Rescan", id="rescan")
                with Horizontal(classes="row"):
                    yield Input(self.src0 or "", placeholder="models/.../model.gguf", id="src")
                    yield Button("Load", id="load")
                yield Static("", id="info")
                yield Label("Recipe")
                with Horizontal(classes="row"):
                    yield Select([(p, p) for p in qc.PRESETS], prompt="preset", id="preset")
                    yield Button("Apply", id="apply")
                with Horizontal(classes="row"):
                    yield Select([], prompt="saved recipe", id="saved")
                    yield Button("Open", id="open")
                with Horizontal(classes="row"):
                    yield Input(self.recipe.get("name", ""), placeholder="recipe name", id="rname")
                    yield Button("Save", id="save")
                yield Label("Base type (every tensor no rule names)")
                yield Select(types, value=self.recipe["base"], allow_blank=False, id="base")
                yield Label("imatrix (IQ1/IQ2 need one; every type gains)")
                yield Input(self.recipe.get("imatrix", ""), placeholder="local/quant/NAME.imatrix", id="imatrix")
                yield Select([], prompt="imatrix files found", id="imats")
                yield Label("Rule: kinds or families")
                yield SelectionList(id="kinds")
                yield Label("Layers (all, 0-3,40, first:2, last:4, every:4)")
                yield Input("all", id="layers")
                yield Label("Type")
                yield Select(types + [("keep source type", qc.KEEP)], value="Q6_K", allow_blank=False, id="rtype")
                with Horizontal(classes="row"):
                    yield Button("Add", id="add", variant="success")
                    yield Button("Replace", id="upd")
                    yield Button("Delete", id="del", variant="error")
                yield Label("Rules (later ones win)")
                yield DataTable(id="rules", cursor_type="row")
            with Vertical(id="right"):
                yield Static("", id="sum")
                with TabbedContent():
                    with TabPane("Layers", id="t-lay"):
                        yield Checkbox("one column per layer", False, id="expand")
                        yield Static("", id="matnote")
                        yield DataTable(id="matrix", zebra_stripes=True)
                    with TabPane("Tensors", id="t-ten"):
                        yield DataTable(id="tensors", cursor_type="row", zebra_stripes=True)
                    with TabPane("Quantize", id="t-q"):
                        with Vertical(id="qside"):
                            yield Label("Output GGUF")
                            yield Input(placeholder="models/NAME/NAME-custom.gguf", id="out")
                            yield Label("Calibration text for the imatrix, GPU layers, chunks")
                            with Horizontal(classes="row"):
                                yield Input(placeholder="calibration .txt", id="calib")
                                yield Input("99", id="ngl", type="integer")
                                yield Input(placeholder="chunks (all)", id="chunks", type="integer")
                            with Horizontal(classes="row"):
                                yield Button("Compute imatrix", id="mkimat")
                                yield Button("Make the GGUF (g)", id="go", variant="success")
                                yield Button("Stop (x)", id="stop", variant="error", disabled=True)
                            with Horizontal(classes="row"):
                                yield Checkbox("then prepare for Almond (pack + configuration)", True, id="prep")
                                yield Button("Prepare for Almond", id="prepbtn")
                            yield Static("", id="almond")
                            yield ProgressBar(id="prog", show_eta=True)
                        yield RichLog(id="log", wrap=False, markup=False, max_lines=5000)
                yield Static("", id="status")
        yield Footer()

    def on_mount(self):
        self.query_one("#rules", DataTable).add_columns("#", "kinds", "layers", "type")
        self.query_one("#tensors", DataTable).add_columns("tensor", "shape", "source", "result", "MiB", "by")
        self.refresh_saved()
        self.scan_models()
        if self.src0:
            self.load_model(self.src0)

    def status(self, msg):
        self.query_one("#status", Static).update(msg)

    def log_line(self, line):
        self.query_one("#log", RichLog).write(line)

    @work(thread=True, exclusive=True, group="scan")
    def scan_models(self):
        found = qc.find_sources()

        def apply():
            sel = self.query_one("#found", Select)
            opts = []
            for path, size in found:
                # the file's name without the shard suffix: the full path is in the field below once picked
                name = re.sub(r"-\d{5}-of-\d{5}", "", os.path.basename(path)).removesuffix(".gguf")
                n = len(qc.shards(path))
                kind = {"mmproj": " [image encoder]", "mtp": " [MTP]"}.get(qc.source_kind(path), "")
                opts.append((f"{name}{kind} {qc.human(size)}" + (f" x{n}" if n > 1 else ""), path))
            sel.set_options(opts)
            self.status(f"{len(opts)} model GGUFs in models/")
        self.call_from_thread(apply)

    # --- model ---------------------------------------------------------------------------------------------------
    @work(thread=True, exclusive=True, group="load")
    def load_model(self, path):
        self.call_from_thread(self.set_loading, path)
        try:
            m = qc.Model(path)
        except Exception as e:
            self.call_from_thread(self.set_loading, None)
            self.call_from_thread(self.status, f"[red]cannot read {path}: {e}")
            return

        imats = qc.find_imatrix(path)
        # the kinds llama-quantize leaves in float whatever it is asked (routers, the indexer, small vectors): the
        # ones still float under a Q8_0 base. The Layers table shows the others, whatever type the recipe gives
        try:
            d = qc.dry_run(m, qc.new_recipe("Q8_0"))
            always_float = {t.kind for t in m.tensors if t.quantizable
                            and d["types"].get(t.name, ("F32",))[0] in ("F32", "F16", "BF16")}
        except Exception:
            always_float = None

        def apply():
            self.always_float = always_float
            self.set_loading(None)
            self.status(f"{os.path.basename(path)}: {len(m.tensors)} tensors read")
            self.show_imatrix(path, imats)
            self.model = m
            src_types = {}
            for t in m.tensors:
                if t.quantizable:
                    src_types[t.src_type] = src_types.get(t.src_type, 0) + t.n
            main = ", ".join(f"{k} {v / 1e9:.2f}B" for k, v in sorted(src_types.items(), key=lambda x: -x[1]))
            name = m.meta.get("general.name", "")
            self.query_one("#info", Static).update(
                f"{name}\n{m.arch}, {m.n_layers} layers, {m.n_params / 1e9:.2f} B params, "
                f"{qc.human(m.src_bytes())}\nweights: {main}"
                + ("\n[#ffb454]already quantized: requantizing loses more than starting from F16/BF16"
                   if any(k not in ("F16", "BF16", "F32") for k in src_types) else ""))
            groups = [g for g in GROUPS if any(qc.kind_group(k) == g for k in m.kinds)]
            sl = self.query_one("#kinds", SelectionList)
            sl.clear_options()
            # Text, not str: a str label is markup, and "[attn]" is read as a (unknown) tag and vanishes
            sl.add_options([(Text(f"[{g}] family", style="bold #9d8cff"), g) for g in groups]
                           + [(Text(k), k) for k in m.kinds])
            out = self.query_one("#out", Input)
            if not out.value:
                base = os.path.basename(path).split("-0000")[0].removesuffix(".gguf")
                out.value = os.path.join(os.path.dirname(path), f"{base}-{self.recipe.get('name') or 'custom'}.gguf")
            self.build_matrix_columns()
            self.fit_default_base()
            self.update_plan()
        self.call_from_thread(apply)

    def imatrix_holes(self, rows=None):
        """Tensors the plan puts in a type that needs imatrix data the imatrix does not have (qc.imatrix_gaps: read
        from the imatrix file itself; the real run stops on the first). Only with an imatrix set: without one the
        "need an imatrix" message covers it."""
        im = self.recipe.get("imatrix")
        if not im or not os.path.exists(im) or not self.dry:
            return []
        if rows is None:
            rows = [(t, *self.final(t, ty), why) for t, ty, why, _ in self.plan]
        return qc.imatrix_gaps({t.name: ty for t, ty, _, _ in rows}, im, self.dry.get("no_imatrix") or ())

    # a base the model's engine runs on every expert tensor, nearest in quality to Q4_K first
    BASE_FALLBACK = ("IQ4_XS", "Q4_0", "Q5_K", "Q6_K", "Q8_0")

    def fit_default_base(self):
        """The untouched default recipe (base Q4_K, no rules) on a model whose engine has no Q4_K kernel for some
        expert role would open with refusals: take the first fallback base the engine runs there, and say so.
        A recipe the user gave, opened or edited is left alone."""
        r = self.recipe
        if self.recipe_given or r.get("rules") or self.history or r.get("base") != "Q4_K":
            return
        eng = es.engine_for(self.model)
        roles = {es.role_of(t.name) for t in self.model.tensors if t.quantizable} & {"gate_up", "down"}
        if eng is None or not roles or all(eng.runs(ro, "Q4_K") is not False for ro in roles):
            return
        for ty in self.BASE_FALLBACK:
            if all(eng.runs(ro, ty) is not False for ro in roles):
                r["base"] = ty
                self.query_one("#base", Select).value = ty
                self.status(f"base Q4_K -> {ty}: {eng.title} has no Q4_K kernel for some experts "
                            "(change the base type to choose another)")
                return

    HOLE_TYPE = "Q2_K"     # the nearest type without the imatrix need (2.62 bpw)

    def action_fix_holes(self):
        """The tensors the imatrix has no data for, in a type that needs it: one rule per tensor kind giving them
        HOLE_TYPE on exactly their layers (ctrl+z undoes)."""
        holes = self.imatrix_holes()
        if not holes:
            self.status("no imatrix gaps to fix")
            return
        by = {t.name: t for t in self.model.tensors}
        kinds = {}
        for n in holes:
            t = by[n]
            kinds.setdefault(t.kind, set()).add(t.layer)
        specs = {}       # one rule per set of layers: the kinds that share it go together
        for kind, layers in sorted(kinds.items()):
            specs.setdefault("all" if None in layers else ranges(sorted(layers)), []).append(kind)
        self.snapshot()
        for spec, ks in specs.items():
            self.recipe["rules"].append({"kinds": ks, "layers": spec, "type": self.HOLE_TYPE})
        self.update_plan(select=len(self.recipe["rules"]) - 1)
        self.status(f"{len(holes)} tensor(s) without imatrix data -> {self.HOLE_TYPE} "
                    f"({len(specs)} rule(s); ctrl+z undoes)")

    def show_imatrix(self, path, found):
        """The imatrix list; an empty imatrix field gets the one in the source's own models/<folder> (a download's
        imatrix_unsloth.gguf), never another model's."""
        sel = self.query_one("#imats", Select)
        top = qc.model_folder(path)
        sel.set_options([(("* " if top and p.startswith(top + os.sep) else "") + os.path.relpath(p, qc.ROOT), p)
                         for p in found])
        field = self.query_one("#imatrix", Input)
        own = [p for p in found if top and p.startswith(top + os.sep)]
        if not field.value.strip() and len(own) == 1:
            field.value = os.path.relpath(own[0], qc.ROOT)
            self.recipe["imatrix"] = field.value
            self.status(f"imatrix: {field.value} (beside the model; clear the field to go without)")

    def expanded(self):
        return self.query_one("#expand", Checkbox).value

    def on_checkbox_changed(self, ev):
        if ev.checkbox.id == "expand" and self.model:
            self.show_plan()

    def set_loading(self, path):
        """A spinner over the model's panes while a GGUF is read (a cold 100 GB model takes a while); the source
        controls are off meanwhile. path None: done."""
        busy = path is not None
        self.query_one("#info", Static).update(f"reading {os.path.basename(path)} …" if busy else "")
        for w in ("#info", "#right"):
            self.query_one(w).loading = busy
        for w in ("#load", "#found", "#rescan", "#src"):
            self.query_one(w).disabled = busy
        if busy:
            self.status(f"reading {path} …")

    def build_matrix_columns(self):
        """The Layers table's columns depend on the plan (show_layers builds them)."""
        self.matrix_cols = []

    def show_layers(self, m, rows):
        """One row per group of layers that have the same tensor kinds and get the same types (Qwen4: the linear
        attention layers, the full attention ones, the MTP block), one column per tensor kind the plan quantizes
        somewhere; kinds that stay float everywhere are listed under the table instead of filling columns."""
        mt = self.query_one("#matrix", DataTable)
        mt.clear(columns=True)
        cells, kinds_of, bytes_of = {}, {}, {}
        for t, ty, b, _ in rows:
            if t.layer is None:
                continue
            kinds_of.setdefault(t.layer, set()).add(t.kind)
            bytes_of[t.layer] = bytes_of.get(t.layer, 0) + b
            cells[(t.layer, t.kind)] = ty
        floats = ("F32", "F16", "BF16")
        af = getattr(self, "always_float", None)
        if af is not None:   # every kind llama-quantize can quantize, even when this recipe keeps it float (BF16)
            quantized = {t.kind for t, _, _, _ in rows if t.layer is not None and t.quantizable
                         and t.kind not in af}
        else:
            quantized = {k for (_, k), ty in cells.items() if ty not in floats}
        kept = sorted({k for (_, k) in cells} - quantized)
        cols = sorted(quantized, key=lambda k: (GROUPS.index(qc.kind_group(k)), k))
        self.matrix_cols = cols
        groups = {}
        for layer in sorted(kinds_of):
            sig = tuple(cells.get((layer, k)) for k in cols) + (frozenset(kinds_of[layer]),)
            groups.setdefault((layer, sig) if self.expanded() else sig, []).append(layer)
        # transposed: one row per tensor kind (a column per kind ran off the right edge), one column per group
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        self.matrix_groups, self.matrix_what = {}, {}
        legend = []
        mt.add_column("family", key="family")
        mt.add_column("tensor", key="tensor")
        for i, (key, layers) in enumerate(groups.items()):
            sig = key[1] if self.expanded() else key
            ks = sig[-1]
            what = ("MTP" if any("nextn" in k for k in ks) else "linear attn" if any(k.startswith("ssm") for k in ks)
                    else "attention" if any(k.startswith("attn") for k in ks) else "layers")
            if any(k.startswith("ple_") for k in ks):
                what += " + PLE"
            if self.expanded():
                g = str(layers[0])
                mt.add_column(f"{g} {what.replace('linear attn', 'lin').replace('attention', 'att')}", key=g)
            else:
                g = letters[i % 26] + (str(i // 26) if i >= 26 else "")
                mt.add_column(f"{g} {what} x{len(layers)}", key=g)
            self.matrix_groups[g] = (ranges(layers), sig)
            self.matrix_what[g] = what
            legend.append((g, what, ranges(layers), qc.human(sum(bytes_of[x] for x in layers))))
        last = None
        eng = es.engine_for(m)
        refused = 0
        hole_names = set(self.imatrix_holes(rows))
        holes_by = {}
        for t, _, _, _ in rows:
            if t.name in hole_names and t.layer is not None:
                for g, (spec, _) in self.matrix_groups.items():
                    if t.layer in qc.parse_layers(spec, m.n_layers):
                        holes_by[(t.kind, g)] = True
        for j, k in enumerate(cols):
            fam = qc.kind_group(k)
            vals = []
            for g, (_, sig) in self.matrix_groups.items():
                ty = sig[j]
                hole = holes_by.get((k, g))
                if not ty:
                    vals.append(Text("·", style="#3a3f58"))
                elif hole:       # no imatrix data for it, in a type that needs one
                    vals.append(Text(f"! {ty}", style="bold #1a1c27 on #ffb454"))
                elif at.refusal(eng, k, ty) and not (eng.key == "qwen" and self.matrix_what[g] == "MTP"):
                    # the engine would refuse it: the cell to change (src/qwen's pack leaves the MTP block out)
                    vals.append(Text(f"x {ty}", style="bold #ffffff on #8b1e3f"))
                    refused += 1
                else:
                    vals.append(Text(ty, style=type_color(ty)))
            mt.add_row(Text(fam if fam != last else "", style="bold #9d8cff"), nice_kind(k), *vals, key=k)
            last = fam
        note = Text()
        if refused:
            note.append(f"{refused} cell(s) marked x: {eng.title} has no kernel for that type there; click one "
                        "to pick another.\n", style="bold #ff5370")
        glob = [(t, ty, b) for t, ty, b, _ in rows if t.layer is None and t.quantizable]
        if glob:
            note.append("Outside the layers: ", style="bold")
            for i, (t, ty, b) in enumerate(glob):
                note.append(("" if i == 0 else ",  ") + f"{nice_kind(t.kind)} ")
                note.append(ty, style=f"bold {type_color(ty)}")
                note.append(f" {qc.human(b)}", style="#8a93b8")
            note.append("\n")
        for g, what, spec, size in ([] if self.expanded() else legend):
            note.append(f"{g}", style="bold #c3e88d")
            note.append(f" {what}, {size}: layers {spec}\n")
        note.append(("Columns: one per layer. " if self.expanded() else
                     "Columns: layers with the same tensors and types. ") +
                    "Click a cell: a type for that tensor on those layers; click a column's name: a type for all "
                    "of its tensors.\nKept as they are (norms, routers, small float tensors): "
                    + (", ".join(nice_kind(k) for k in kept) or "none"), style="#8a93b8")
        self.query_one("#matnote", Static).update(note)

    # --- recipe <-> widgets --------------------------------------------------------------------------------------
    def refresh_saved(self):
        files = sorted(glob.glob(os.path.join(qc.RECIPES, "*.json")))
        self.query_one("#saved", Select).set_options([(os.path.basename(f)[:-5], f) for f in files])

    def recipe_from_widgets(self):
        self.recipe["base"] = self.query_one("#base", Select).value
        self.recipe["imatrix"] = self.query_one("#imatrix", Input).value.strip()
        self.recipe["name"] = self.query_one("#rname", Input).value.strip()

    def widgets_from_recipe(self):
        self.query_one("#base", Select).value = self.recipe["base"]
        self.query_one("#imatrix", Input).value = self.recipe.get("imatrix", "")
        self.query_one("#rname", Input).value = self.recipe.get("name", "")

    def show_rules(self, select=None):
        t = self.query_one("#rules", DataTable)
        t.clear()
        for i, r in enumerate(self.recipe["rules"]):
            t.add_row(str(i + 1), ",".join(r.get("kinds") or ["*"]), r.get("layers") or "all",
                      Text(r["type"], style=type_color(r["type"])), key=str(i))
        if select is not None and self.recipe["rules"]:
            t.move_cursor(row=max(0, min(select, len(self.recipe["rules"]) - 1)))

    def rule_from_editor(self):
        kinds = list(self.query_one("#kinds", SelectionList).selected)
        layers = self.query_one("#layers", Input).value.strip() or "all"
        if self.model:
            try:
                qc.parse_layers(layers, self.model.n_layers)
            except ValueError:
                self.status(f"[red]layers: cannot read '{layers}'")
                return None
        if not kinds:
            self.status("[red]a rule needs at least one kind or family")
            return None
        return {"kinds": kinds, "layers": layers, "type": self.query_one("#rtype", Select).value}

    def selected_rule(self):
        t = self.query_one("#rules", DataTable)
        if not self.recipe["rules"] or t.cursor_row is None or t.cursor_row < 0:
            return None
        return min(t.cursor_row, len(self.recipe["rules"]) - 1)

    # --- events --------------------------------------------------------------------------------------------------
    def on_button_pressed(self, ev):
        b = ev.button.id
        if b == "rescan":
            self.scan_models()
        elif b == "load":
            self.load_model(self.query_one("#src", Input).value.strip())
        elif b == "apply":
            p = self.query_one("#preset", Select).value
            if self.model and p != Select.BLANK:
                im = self.recipe.get("imatrix", "")
                self.snapshot()
                self.recipe = qc.preset(p, self.model)
                self.recipe["imatrix"] = im
                self.widgets_from_recipe()
                self.update_plan()
        elif b == "open":
            f = self.query_one("#saved", Select).value
            if f != Select.BLANK:
                self.snapshot()
                self.recipe = qc.load_recipe(f)
                self.widgets_from_recipe()
                self.update_plan()
        elif b == "save":
            self.action_save()
        elif b == "add":
            self.action_add_rule()
        elif b == "upd":
            i, r = self.selected_rule(), self.rule_from_editor()
            if i is not None and r:
                self.snapshot()
                self.recipe["rules"][i] = r
                self.update_plan(select=i)
        elif b == "del":
            self.action_del_rule()
        elif b == "mkimat":
            self.make_imatrix()
        elif b == "go":
            self.action_quantize()
        elif b == "prepbtn":
            self.prepare(self.query_one("#out", Input).value.strip())
        elif b == "stop":
            self.action_stop()

    def on_select_changed(self, ev):
        if ev.select.id == "imats" and ev.value != Select.BLANK:
            self.query_one("#imatrix", Input).value = os.path.relpath(ev.value, qc.ROOT)
            self.update_plan()
            return
        if ev.select.id == "found" and ev.value != Select.BLANK:
            self.query_one("#src", Input).value = ev.value
            self.query_one("#out", Input).value = ""
            self.load_model(ev.value)
        elif ev.select.id == "base" and self.model:
            self.update_plan()

    def on_input_submitted(self, ev):
        if ev.input.id == "src":
            self.load_model(ev.value.strip())
        elif ev.input.id in ("imatrix", "rname"):
            self.update_plan()

    def on_data_table_row_highlighted(self, ev):
        if ev.data_table.id != "rules" or ev.row_key is None:
            return
        i = int(ev.row_key.value)
        if i >= len(self.recipe["rules"]):
            return
        r = self.recipe["rules"][i]
        sl = self.query_one("#kinds", SelectionList)
        sl.deselect_all()
        for k in r.get("kinds") or []:
            try:
                sl.select(k)
            except Exception:
                pass
        self.query_one("#layers", Input).value = r.get("layers") or "all"
        self.query_one("#rtype", Select).value = r["type"]

    def on_data_table_cell_selected(self, ev):
        """A Layers cell: its type menu (the tensor kind of the row, the layers of the column)."""
        if ev.data_table.id != "matrix" or not self.model:
            return
        col = ev.cell_key.column_key.value
        kind = ev.cell_key.row_key.value
        spec = self.matrix_groups[col][0] if col in self.matrix_groups else "all"
        # the editor shows the same, so a rule can also be made from there
        sl = self.query_one("#kinds", SelectionList)
        sl.deselect_all()
        sl.select(kind)
        self.query_one("#layers", Input).value = spec
        cur = ev.value.plain if hasattr(ev.value, "plain") and col in self.matrix_groups else None
        where = f"layers {spec}" if spec != "all" else "every layer"
        self.pick_type([kind], spec, f"{nice_kind(kind)} - {where}", cur)

    def on_data_table_header_selected(self, ev):
        """A Layers column header: one type for every tensor of those layers."""
        if ev.data_table.id != "matrix" or not self.model:
            return
        g = ev.column_key.value
        if g not in self.matrix_groups:
            return
        spec, sig = self.matrix_groups[g]
        kinds = [k for k, ty in zip(self.matrix_cols, sig) if ty]
        self.pick_type(kinds, spec, f"every quantized tensor of column {g} - layers {spec}", None)

    def pick_type(self, kinds, spec, title, current):
        eng = es.engine_for(self.model)
        # the row lengths of the tensors this pick covers: a type whose block does not divide them cannot be used
        try:
            layers = qc.parse_layers(spec, self.model.n_layers)
        except ValueError:
            layers = set()
        rows = {int(t.shape[0]) for t in self.model.tensors
                if t.quantizable and t.kind in kinds and (t.layer is None or t.layer in layers)}
        opts = []
        for ty in qc.TYPES + [qc.KEEP]:
            imp = at.impossible(ty, rows)
            no = None if imp else (next((r for r in (at.refusal(eng, k, ty) for k in kinds) if r), None))
            # unusable types are dimmed, so the usable ones stand out
            label = Text(f"{ty:<8}", style="dim" if imp or no else f"bold {type_color(ty)}")
            if ty == qc.KEEP:
                label.append(" the source's type")
            else:
                try:
                    label.append(f" {qc.bpw(ty):5.2f} bpw")
                except KeyError:
                    pass
            if ty in qc.NEED_IMATRIX:
                label.append("  imatrix", style="#ffb454")
            if imp:
                label.append(f"  impossible here: {imp}", style="#8a93b8")
            elif no:
                label.append(f"  x {eng.title}: {no}", style="#ff5370")
            if ty == current:
                label.append("  (now)", style="#c3e88d")
            opts.append((ty, label))
        same = [r for r in self.recipe["rules"]
                if sorted(r.get("kinds") or []) == sorted(kinds) and (r.get("layers") or "all") == spec]
        if same:
            opts.insert(0, (REMOVE, Text(f"remove the rule that set {same[-1]['type']} here "
                                         "(back to the other rules / the base type)", style="bold #82aaff")))

        def done(ty):
            if ty:
                self.set_rule(kinds, spec, ty)
        self.push_screen(TypePick(title, opts, current), done)

    def set_rule(self, kinds, spec, ty):
        """A rule from a menu: replaces a rule with the same kinds and layers (so clicking again changes it, not
        piles up), added last so it wins."""
        rules = [r for r in self.recipe["rules"]
                 if not (sorted(r.get("kinds") or []) == sorted(kinds) and (r.get("layers") or "all") == spec)]
        if ty != REMOVE:
            rules.append({"kinds": list(kinds), "layers": spec, "type": ty})
        self.snapshot()
        self.recipe["rules"] = rules
        self.update_plan(select=len(rules) - 1)
        what = ', '.join(kinds) if len(kinds) < 4 else f'{len(kinds)} kinds'
        self.status(f"rule removed: {what} at {spec} (ctrl+z undoes)" if ty == REMOVE else
                    f"rule {len(rules)}: {what} at {spec} -> {ty} (ctrl+z undoes)")

    # --- actions -------------------------------------------------------------------------------------------------
    def action_add_rule(self):
        r = self.rule_from_editor()
        if r:
            self.snapshot()
            self.recipe["rules"].append(r)
            self.update_plan(select=len(self.recipe["rules"]) - 1)

    def snapshot(self):
        self.recipe_from_widgets()
        self.history.append(copy.deepcopy(self.recipe))
        del self.history[:-100]

    def action_undo(self):
        if isinstance(self.screen, TypePick):
            return
        if not self.history:
            self.status("nothing to undo")
            return
        self.recipe = self.history.pop()
        self.widgets_from_recipe()
        self.update_plan(select=len(self.recipe["rules"]) - 1)
        self.status(f"undone: {len(self.recipe['rules'])} rule(s), {len(self.history)} more step(s) to undo")

    def action_del_rule(self):
        i = self.selected_rule()
        if i is not None:
            self.snapshot()
            del self.recipe["rules"][i]
            self.update_plan(select=i)

    def action_move(self, d):
        i = self.selected_rule()
        if i is None or not 0 <= i + d < len(self.recipe["rules"]):
            return
        self.snapshot()
        rs = self.recipe["rules"]
        rs[i], rs[i + d] = rs[i + d], rs[i]
        self.update_plan(select=i + d)

    def action_save(self):
        self.recipe_from_widgets()
        name = self.recipe["name"] or "custom"
        path = os.path.join(qc.RECIPES, f"{name}.json")
        qc.save_recipe(self.recipe, path)
        self.refresh_saved()
        self.status(f"saved {os.path.relpath(path, qc.ROOT)}")

    # --- the plan ------------------------------------------------------------------------------------------------
    def update_plan(self, select=None):
        if not self.model:
            return
        self.recipe_from_widgets()
        self.show_rules(select)
        self.plan = qc.resolve(self.model, self.recipe)
        self.dry, self.dry_err = None, None
        self.show_plan()
        self.check_plan()

    @work(thread=True, exclusive=True, group="dry")
    def check_plan(self):
        try:
            d = qc.dry_run(self.model, self.recipe, self.plan)
            err = None
        except Exception as e:
            d, err = None, str(e)

        def apply():
            self.dry, self.dry_err = d, err
            self.show_plan()
        self.call_from_thread(apply)

    def final(self, t, ty):
        """the type the tensor really gets: llama-quantize's answer when the dry run worked"""
        if self.dry and t.name in self.dry["types"]:
            return self.dry["types"][t.name]
        return ty, qc.tensor_bytes(t, ty)

    def show_plan(self):
        m, plan = self.model, self.plan
        s = qc.summary(m, plan)
        rows = [(t, *self.final(t, ty), why) for t, ty, why, _ in plan]
        by = {}
        for t, ty, b, _ in rows:
            by.setdefault(ty, [0, 0])
            by[ty][0] += t.n
            by[ty][1] += b
        total = self.dry["bytes"] if self.dry else s["bytes"]
        bits = self.dry["bpw"] if self.dry else s["bpw"]
        txt = Text()
        txt.append("This recipe would make: ", style="bold")
        txt.append(f"{qc.human(total)}", style="bold #c3e88d")
        txt.append(f"  {bits:.3f} bpw", style="bold")
        txt.append(f"   (source {qc.human(m.src_bytes())}; ")
        txt.append("checked by llama-quantize --dry-run)" if self.dry else
                   f"estimate - dry run: {self.dry_err})" if self.dry_err else "estimate, dry run …)",
                   style="#8a93b8" if self.dry else "#ffb454")
        txt.append("\n")
        for ty, (n, b) in sorted(by.items(), key=lambda x: -x[1][1]):
            if b < total * 0.001:
                continue
            txt.append(f"{ty:>8}", style=f"bold {type_color(ty)}")
            txt.append(f" {100 * b / total:4.1f}% ({qc.human(b)})  ")
        holes = self.imatrix_holes(rows)
        if holes:
            txt.append(f"\n{len(holes)} tensor(s) in IQ1/IQ2 have no data in the imatrix ({holes[0]}"
                       + (f" and {len(holes) - 1} more" if len(holes) > 1 else "") + "): llama-quantize stops on them; "
                       "press f to give them Q2_K (no imatrix needed), or pick types (marked ! in Layers)",
                       style="bold #ff5370")
        need = sorted({ty for _, ty, _, _ in rows if ty in qc.NEED_IMATRIX})
        if need and not self.recipe.get("imatrix"):
            txt.append(f"\n{', '.join(need)} need an imatrix: llama-quantize refuses them without one",
                       style="bold #ff5370")
        elif self.recipe.get("imatrix") and not os.path.exists(self.recipe["imatrix"]):
            txt.append(f"\nimatrix {self.recipe['imatrix']} does not exist yet", style="#ffb454")
        verdict = self.show_almond(rows)
        if verdict:
            txt.append("\n")
            txt.append_text(verdict)
        self.query_one("#sum", Static).update(txt)

        # Layers: layers with the same tensors and the same result types are one row
        self.show_layers(m, rows)

        # Tensors
        tt = self.query_one("#tensors", DataTable)
        tt.clear()
        for t, ty, b, why in rows:
            tt.add_row(t.name, "x".join(map(str, t.shape)), t.src_type, Text(ty, style=type_color(ty)),
                       f"{b / 2**20:.1f}", why if t.quantizable else "-")

    # --- Almond's engine ---------------------------------------------------------------------------------------
    def show_almond(self, rows=None):
        """Whether the Almond engine for this model runs the GGUF this plan makes (engine_types, read from the
        engine sources), and whether almond-quant can prepare it (almond_target, src/qwen only)."""
        w = self.query_one("#almond", Static)
        if rows is None:
            rows = [(t, *self.final(t, ty), why) for t, ty, why, _ in self.plan]
        eng, errors, warnings = at.check(self.model, {t.name: ty for t, ty, _, _ in rows})
        tgt, why = at.target(self.model, self.dry["bytes"] if self.dry else None)
        self.almond_ok = eng is not None and not errors
        if eng is None:
            w.update(Text(f"Almond: no engine for {self.model.arch}; the GGUF is for llama.cpp", style="#8a93b8"))
            return None
        txt = Text(f"Almond ({eng.title}): ", style="bold")
        if errors:
            txt.append("the engine would refuse this plan\n", style="bold #ff5370")
            for e in errors:
                txt.append(f"  {e}\n", style="#ff5370")
        else:
            txt.append("types the engine runs\n", style="#c3e88d")
        for wn in warnings:
            txt.append(f"  {wn}\n", style="#ffb454")
        if eng.note:
            txt.append(f"  {eng.note}\n", style="#8a93b8")
        txt.append(f"  Prepare for Almond: {tgt['template'] if tgt else 'not for this engine yet (' + why + ')'}\n",
                   style="#8a93b8")
        w.update(txt)
        if errors:
            return Text(f"Almond's engine would refuse this: {errors[0].split(':')[0]} (details in Quantize)",
                        style="bold #ff5370")
        return Text(f"Almond's engine runs these types ({eng.title})", style="#c3e88d")

    def prepare(self, gguf):
        """iq_pack.py on the GGUF, then the configuration (almond_target.write_config)."""
        if self.busy:
            return
        if os.path.exists(gguf):
            m = qc.Model(gguf)
            tgt, why = at.target(m, m.src_bytes())      # the template that holds a file of this size
        else:
            tgt, why = None, f"{gguf} does not exist"
        if tgt is None:
            self.status(f"[red]prepare: {why}")
            return
        nm = at.names_for(gguf)
        if os.path.exists(nm["config"]):
            self.status(f"[red]{at.rel(nm['config'])} exists: nothing is overwritten")
            return
        self.query_one(TabbedContent).active = "t-q"
        if not tgt["pack"]:      # src/qwen35 reads the GGUF as it is: the configuration is all
            self.finish_prepare(tgt, gguf, None)
            return
        self.run_tool(at.pack_cmd(gguf, nm["pack"]), f"pack -> {at.rel(nm['pack'])}", None,
                      then=lambda: self.finish_prepare(tgt, gguf, nm["pack"]))

    def finish_prepare(self, tgt, gguf, pack):
        try:
            path, notes = at.write_config(tgt, gguf, pack)
        except Exception as e:
            self.status(f"[red]configuration: {e}")
            return
        slug = at.names_for(gguf)["slug"]
        for n in notes:
            self.log_line(n)
        self.log_line(f"configuration {at.rel(path)}: ./almond serve --model {tgt['router']} --config {at.rel(path)}")
        self.status(f"ready: {at.rel(path)} (./almond -m {slug} through the router)")

    # --- running llama.cpp ---------------------------------------------------------------------------------------
    def set_busy(self, b):
        self.busy = b
        self.query_one("#go", Button).disabled = b
        self.query_one("#mkimat", Button).disabled = b
        self.query_one("#stop", Button).disabled = not b

    def action_quantize(self):
        if self.busy or not self.model:
            return
        self.recipe_from_widgets()
        out = self.query_one("#out", Input).value.strip()
        if not out:
            self.status("[red]no output path")
            return
        if os.path.abspath(out) == os.path.abspath(self.model.path):
            self.status("[red]the output is the source")
            return
        need = {ty for t, ty, _, _ in self.plan if ty in qc.NEED_IMATRIX}
        if need and not (self.recipe.get("imatrix") and os.path.exists(self.recipe["imatrix"])):
            self.status(f"[red]{', '.join(sorted(need))} need an imatrix (Compute imatrix, or set the path)")
            return
        holes = self.imatrix_holes()
        if holes:
            self.status(f"[red]{len(holes)} IQ1/IQ2 tensor(s) without imatrix data ({holes[0]}…): "
                        "llama-quantize would stop; see the summary")
            return
        if os.path.exists(out):
            self.status(f"[red]{out} exists: choose another name (nothing is overwritten)")
            return
        prep = self.query_one("#prep", Checkbox).value and at.target(self.model)[0] is not None
        if prep and not getattr(self, "almond_ok", False):
            self.status("[red]Almond's engine would refuse these types (see the Quantize tab); "
                        "untick 'prepare for Almond' to make the GGUF anyway")
            return
        self.query_one(TabbedContent).active = "t-q"
        cmd = qc.quantize_cmd(self.model, self.recipe, out, plan=self.plan)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        # the recipe goes beside the GGUF, so the file says how it was made
        qc.save_recipe(dict(self.recipe, source=self.model.path), out.removesuffix(".gguf") + ".recipe.json")
        self.run_tool(cmd, f"quantizing to {out}", out, then=(lambda: self.prepare(out)) if prep else None)

    def make_imatrix(self):
        if self.busy or not self.model:
            return
        calib = self.query_one("#calib", Input).value.strip()
        if not calib or not os.path.exists(calib):
            self.status("[red]calibration text not found")
            return
        out = self.query_one("#imatrix", Input).value.strip() or os.path.join(
            qc.ROOT, "local", "quant", os.path.basename(self.model.path).split("-0000")[0].removesuffix(".gguf")
            + ".imatrix")
        self.query_one("#imatrix", Input).value = out
        ngl = self.query_one("#ngl", Input).value or "99"
        chunks = self.query_one("#chunks", Input).value or None
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        self.run_tool(qc.imatrix_cmd(self.model.path, calib, out, int(ngl), chunks), f"imatrix -> {out}", None)

    @work(thread=True, exclusive=True, group="tool")
    def run_tool(self, cmd, what, out, then=None):
        self.stop_flag.clear()
        self.call_from_thread(self.set_busy, True)
        self.call_from_thread(self.status, what + " …")
        self.call_from_thread(self.log_line, "$ " + " ".join(cmd))
        prog = self.query_one("#prog", ProgressBar)

        def on_line(line):
            mm = qc.PROGRESS_RE.search(line)
            if mm:
                a, b = int(mm.group(1)), int(mm.group(2))
                self.call_from_thread(prog.update, total=b, progress=a)
            self.call_from_thread(self.log_line, line)
        try:
            rc = qc.stream(cmd, on_line)
        except Exception as e:
            rc = f"error: {e}"
        if self.stop_flag.is_set():
            msg = f"[#ffb454]{what}: stopped"
            if out and os.path.exists(out):
                os.remove(out)      # a partial GGUF is not a model
        elif rc == 0:
            msg = f"{what}: done" + (f", {qc.human(os.path.getsize(out))}" if out and os.path.exists(out) else "")
        else:
            msg = f"[red]{what}: failed ({rc}), see the log"
            if out and os.path.exists(out):
                os.remove(out)      # a failed run leaves a GGUF without its tensors
        self.call_from_thread(self.status, msg)
        self.call_from_thread(self.set_busy, False)
        if out is None and self.model:
            self.call_from_thread(self.update_plan)
        if then and rc == 0 and not self.stop_flag.is_set():
            self.call_from_thread(then)

    def action_stop(self):
        p = qc.stream.proc
        if p and p.poll() is None:
            self.stop_flag.set()
            p.terminate()

    def on_unmount(self):
        self.action_stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?")
    ap.add_argument("--recipe")
    a = ap.parse_args()
    QuantApp(a.src, qc.load_recipe(a.recipe) if a.recipe else None).run()


if __name__ == "__main__":
    main()
