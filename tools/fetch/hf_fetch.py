#!/usr/bin/env python3
"""hf_fetch - download quantizations of a Hugging Face GGUF repository into models/ with aria2c.

    ./almond-fetch https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
    ./almond-fetch unsloth/Qwen4-35B-A3B-GGUF --list
    ./almond-fetch unsloth/Qwen4-35B-A3B-GGUF -q UD-Q4_K_XL -q Q8_0 --mmproj

Lists the quantizations in the repository (the GGUF files grouped by quantization, split shards and
sub-folders together, with their total size), lets you tick one or more in a checklist and downloads
them with aria2c (4 connections per file by default) into models/<repo-name>/, keeping the repository's
folder layout. Downloads resume (aria2c -c). HF_TOKEN from the environment is sent for gated repositories.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from collections import OrderedDict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HF = "https://huggingface.co"

QUANT_RE = re.compile(
    r"((?:UD-)?(?:IQ\d_[A-Z0-9_]+|IQ\d[A-Z]*|Q\d_K(?:_[A-Z0-9]+)?|Q\d_[01](?:_L)?|Q\d_K|TQ\d_\d|"
    r"MXFP4(?:_MOE)?|NVFP4|BF16|F16|F32))", re.IGNORECASE)


def parse_repo(s):
    s = s.strip()
    if s.startswith("http"):
        p = urllib.parse.urlparse(s).path.strip("/").split("/")
        if len(p) < 2:
            sys.exit(f"hf_fetch: cannot read a repository from {s}")
        rev = p[3] if len(p) >= 4 and p[2] in ("tree", "blob", "resolve") else "main"
        return f"{p[0]}/{p[1]}", rev
    return s.strip("/"), "main"


def http_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "almond-hf-fetch"})
    tok = os.environ.get("HF_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def list_files(repo, rev):
    url = f"{HF}/api/models/{repo}/tree/{urllib.parse.quote(rev, safe='')}?recursive=true"
    out = []
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "almond-hf-fetch"})
        tok = os.environ.get("HF_TOKEN")
        if tok:
            req.add_header("Authorization", f"Bearer {tok}")
        with urllib.request.urlopen(req, timeout=60) as r:
            out += json.load(r)
            link = r.headers.get("Link", "")
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return [f for f in out if f.get("type") == "file"]


def quant_of(path):
    """Quantization label of a GGUF path, or None for files that are not model weights (mmproj, imatrix)."""
    name = os.path.basename(path)
    low = path.lower()
    if "mmproj" in low or "imatrix" in low or "mtp" in low.split("/")[0] or os.path.basename(low).startswith("mtp"):
        return None
    folder = os.path.dirname(path)
    if folder:  # unsloth-style: UD-Q4_K_XL/Model-UD-Q4_K_XL-00001-of-00003.gguf
        m = QUANT_RE.search(os.path.basename(folder))
        if m:
            return os.path.basename(folder)
    stem = re.sub(r"-\d{5}-of-\d{5}", "", name[:-5])
    ms = list(QUANT_RE.finditer(stem))
    return ms[-1].group(1) if ms else stem


def local_path(p):
    """Where a repository file is saved: Unsloth names some GGUFs `.gguf_file` (the imatrix, the separate Engram/PLE
    tables) so the Hub does not list them as models; they are saved as `.gguf`, which is what the tools read."""
    return p.removesuffix("_file") if p.endswith(".gguf_file") else p


def group(files):
    quants, extra = OrderedDict(), []
    for f in files:
        p = f["path"]
        if p.endswith(".gguf_file"):     # imatrix, Engram/PLE tables: never a quantization of the model
            extra.append(f)
            continue
        if not p.endswith(".gguf"):
            continue
        q = quant_of(p)
        if q is None:
            extra.append(f)
        else:
            quants.setdefault(q, []).append(f)
    return quants, extra


def size_of(f):
    return (f.get("lfs") or {}).get("size") or f.get("size") or 0


def gib(n):
    return f"{n / 2**30:7.2f} GiB"


def aria2_input(repo, rev, files, dest):
    """Write aria2c's input file (one entry per file, kept in the repository's layout) and return its path."""
    os.makedirs(dest, exist_ok=True)
    lines = []
    for f in files:
        p = f["path"]
        url = f"{HF}/{repo}/resolve/{urllib.parse.quote(rev, safe='')}/{urllib.parse.quote(p)}"
        lines += [url, f"  dir={os.path.join(dest, os.path.dirname(p))}", f"  out={os.path.basename(local_path(p))}"]
    listfile = os.path.join(dest, ".hf_fetch.aria2")
    with open(listfile, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return listfile


def aria2_cmd(listfile, conns):
    if not shutil.which("aria2c"):
        sys.exit("hf_fetch: aria2c not found (install the aria2 package)")
    cmd = ["aria2c", "-c", "-x", str(conns), "-s", str(conns), "-j", "1", "-k", "8M",
           "--file-allocation=none", "--auto-file-renaming=false", "-i", listfile]
    tok = os.environ.get("HF_TOKEN")
    if tok:
        cmd += ["--header", f"Authorization: Bearer {tok}"]
    return cmd


def size_mismatch(files, dest):
    bad = []
    for f in files:
        p = os.path.join(dest, local_path(f["path"]))
        if size_of(f) and (not os.path.exists(p) or os.path.getsize(p) != size_of(f)):
            bad.append(f["path"])
    return bad


def rate(n):
    return f"{n / 2**20:6.1f} MiB/s"


def eta(left, speed):
    if speed <= 0:
        return "--:--"
    s = int(left / speed)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def run_tui(repo, rev, quants, extra, dest0, conns):
    """Checklist and destination folder, then the download with a progress bar per file (aria2c's RPC)."""
    import secrets
    import socket
    from textual.app import App
    from textual.binding import Binding
    from textual.containers import Horizontal, VerticalScroll
    from textual.widgets import Footer, Header, Input, Label, ProgressBar, SelectionList, Static

    items = [(f"{q:<22} {gib(sum(size_of(f) for f in fs))}  ({len(fs)} file{'s' if len(fs) > 1 else ''})", ("q", q))
             for q, fs in quants.items()]
    items += [(f"{f['path']:<22} {gib(size_of(f))}  (extra)", ("x", f["path"])) for f in extra]

    def files_of(selected):
        out = []
        for kind, v in selected:
            out += quants[v] if kind == "q" else [f for f in extra if f["path"] == v]
        return out

    class Fetch(App):
        TITLE = f"hf_fetch - {repo}"
        CSS = """
        #pick { height: 1fr; }
        #destrow { height: 3; }
        #destrow Label { padding: 1 1 0 0; }
        #dest { width: 1fr; }
        #bars { height: 1fr; }
        .row { height: 1; }
        .name { width: 1fr; }
        .stat { width: 46; }
        ProgressBar { width: 52; }
        #totrow { height: 1; margin-top: 1; }
        """
        # priority: the SelectionList would otherwise take Enter as a toggle, like Space
        BINDINGS = [Binding("enter", "go", "Download ticked", priority=True),
                    Binding("ctrl+d", "go", "Download", show=False, priority=True),
                    Binding("escape", "quit", "Quit"), Binding("ctrl+q", "quit", "Quit", show=False)]

        def __init__(self):
            super().__init__()
            self.proc = None
            self.result = 0

        def compose(self):
            yield Header()
            yield Static("Space ticks, Tab moves to the folder field, Enter downloads, Esc quits "
                         "(a stopped download resumes when run again).", id="help")
            yield SelectionList(*items, id="pick")
            with Horizontal(id="destrow"):
                yield Label("Folder:")
                yield Input(value=dest0, id="dest")
            yield Static("Selected: 0", id="tot")
            yield VerticalScroll(id="bars")
            yield Footer()

        def on_mount(self):
            self.query_one("#bars").display = False
            self.query_one("#pick").focus()

        def on_selection_list_selected_changed(self, _):
            fs = files_of(self.query_one("#pick").selected)
            self.query_one("#tot").update(f"Selected: {len(fs)} file(s), total {gib(sum(map(size_of, fs))).strip()}")

        def action_go(self):
            if self.proc is not None:
                return
            fs = files_of(self.query_one("#pick").selected)
            if not fs:
                self.notify("Nothing ticked.", severity="warning")
                return
            dest = os.path.abspath(os.path.expanduser(self.query_one("#dest").value.strip() or dest0))
            try:
                listfile = aria2_input(repo, rev, fs, dest)
            except OSError as e:
                self.notify(f"{dest}: {e}", severity="error")
                return
            free = shutil.disk_usage(dest).free
            need = sum(size_of(f) for f in fs if not os.path.exists(os.path.join(dest, local_path(f["path"]))))
            if need > free:
                self.notify(f"Not enough space in {dest}: {gib(need).strip()} needed, {gib(free).strip()} free",
                            severity="error")
                return
            self.files, self.dest, self.listfile = fs, dest, listfile
            self.start(listfile, conns)

        def start(self, listfile, conns):
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
            s.close()
            self.secret = secrets.token_hex(16)
            cmd = aria2_cmd(listfile, conns) + [
                "--enable-rpc", "--rpc-listen-all=false", f"--rpc-listen-port={self.port}",
                f"--rpc-secret={self.secret}", "--quiet=true"]
            self.log_path = os.path.join(self.dest, ".hf_fetch.log")
            self.proc = subprocess.Popen(cmd, stdout=open(self.log_path, "w"), stderr=subprocess.STDOUT)
            for w in ("#pick", "#destrow", "#help"):
                self.query_one(w).display = False
            bars = self.query_one("#bars")
            bars.display = True
            self.rows = {}
            for f in self.files:
                full = os.path.join(self.dest, local_path(f["path"]))
                bar = ProgressBar(total=size_of(f) or None, show_eta=False)
                stat = Label("waiting", classes="stat")
                bars.mount(Horizontal(Label(f["path"], classes="name"), bar, stat, classes="row"))
                self.rows[full] = (bar, stat, size_of(f))
            self.totbar = ProgressBar(total=sum(map(size_of, self.files)) or None, show_eta=False)
            self.totstat = Label("", classes="stat")
            bars.mount(Horizontal(Label(f"Total -> {self.dest}", classes="name"), self.totbar, self.totstat,
                                  id="totrow"))
            self.sub_title = f"downloading into {self.dest}, {conns} connections"
            self.timer = self.set_interval(0.5, self.poll)

        def rpc(self, method, *params):
            body = json.dumps({"jsonrpc": "2.0", "id": "1", "method": method,
                               "params": [f"token:{self.secret}", *params]}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/jsonrpc", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=2) as r:
                return json.load(r)["result"]

        def poll(self):
            if self.proc.poll() is not None:  # aria2c gone without our shutdown
                self.timer.stop()
                self.finish(f"aria2c exited ({self.proc.returncode}), see {self.log_path}")
                return
            keys = ["status", "completedLength", "totalLength", "downloadSpeed", "files", "errorMessage"]
            try:
                tasks = (self.rpc("aria2.tellActive", keys) + self.rpc("aria2.tellWaiting", 0, 1000, keys)
                         + self.rpc("aria2.tellStopped", 0, 1000, keys))
            except OSError:
                return  # RPC not up yet
            done = errors = speed = got = 0
            for t in tasks:
                path = t["files"][0]["path"] if t.get("files") else ""
                row = self.rows.get(os.path.abspath(path)) if path else None
                c, sp = int(t["completedLength"]), int(t["downloadSpeed"])
                if row is None:
                    continue
                bar, stat, size = row
                if t["status"] == "complete":
                    c = size or c
                    done += 1
                    stat.update("done")
                elif t["status"] == "error":
                    errors += 1
                    stat.update(("error: " + t.get("errorMessage", ""))[:46])
                elif t["status"] == "active":
                    stat.update(f"{gib(c)} {rate(sp)} {eta((size or c) - c, sp)}")
                else:
                    stat.update("waiting" if c == 0 else f"{gib(c)} paused")
                bar.update(progress=c)
                got += c
                speed += sp
            total = sum(r[2] for r in self.rows.values())
            self.totbar.update(progress=got)
            self.totstat.update(f"{gib(got)} {rate(speed)} {eta(total - got, speed)}")
            if done + errors == len(self.rows) and tasks:
                self.timer.stop()
                self.shutdown_aria2()
                if errors:
                    self.finish(f"{errors} file(s) failed, see {self.log_path}; run again to resume")
                    return
                bad = size_mismatch(self.files, self.dest)
                if bad:
                    self.finish("Size mismatch: " + ", ".join(bad))
                    return
                os.remove(self.listfile)
                self.finish(None)

        def finish(self, err):
            self.result = 1 if err else 0
            self.totstat.update("failed" if err else "done")
            self.sub_title = err or f"done: {len(self.files)} file(s) in {self.dest} - Esc quits"
            self.notify(err or "Download complete.", severity="error" if err else "information", timeout=30)

        def shutdown_aria2(self):
            if self.proc is None or self.proc.poll() is not None:
                return
            try:
                self.rpc("aria2.shutdown")
                self.proc.wait(10)
            except Exception:
                self.proc.terminate()
                self.proc.wait(10)

        def action_quit(self):
            self.shutdown_aria2()  # what was fetched stays; aria2c -c resumes it
            self.exit(self.result)

    return Fetch().run() or 0


def download(repo, rev, files, dest, conns):
    listfile = aria2_input(repo, rev, files, dest)
    cmd = aria2_cmd(listfile, conns) + ["--console-log-level=warn", "--summary-interval=0"]
    total = sum(size_of(f) for f in files)
    print(f"Downloading {len(files)} file(s), {gib(total).strip()}, into {dest} ({conns} connections)")
    rc = subprocess.call(cmd)
    if rc == 0:
        os.remove(listfile)
        bad = size_mismatch(files, dest)
        if bad:
            print("Size mismatch: " + ", ".join(bad))
            return 1
        print("Done.")
    return rc


def main():
    ap = argparse.ArgumentParser(description="Download GGUF quantizations from Hugging Face into models/ with aria2c.")
    ap.add_argument("repo", help="https://huggingface.co/OWNER/NAME or OWNER/NAME")
    ap.add_argument("-q", "--quant", action="append", default=[], help="quantization to download, no checklist (repeatable)")
    ap.add_argument("--mmproj", action="store_true", help="with -q: also the mmproj (image encoder) and MTP files")
    ap.add_argument("-x", "--extra", action="append", default=[],
                    help="an extra file whose path contains this text, e.g. imatrix (repeatable; works without -q)")
    ap.add_argument("--list", action="store_true", help="only list the quantizations")
    ap.add_argument("-c", "--connections", type=int, default=4, help="aria2c connections per file (default 4)")
    ap.add_argument("-o", "--out", help="destination folder (default models/<repo-name>)")
    ap.add_argument("--rev", help="branch or revision (default main)")
    a = ap.parse_args()

    repo, rev = parse_repo(a.repo)
    rev = a.rev or rev
    try:
        files = list_files(repo, rev)
    except urllib.error.HTTPError as e:
        sys.exit(f"hf_fetch: {repo}@{rev}: HTTP {e.code} (gated or private? set HF_TOKEN)")
    quants, extra = group(files)
    if not quants and not extra:
        sys.exit(f"hf_fetch: no GGUF files in {repo}@{rev}")

    if a.list:
        for q, fs in quants.items():
            print(f"{q:<24} {gib(sum(size_of(f) for f in fs))}  {len(fs)} file(s)")
        for f in extra:
            print(f"{f['path']:<24} {gib(size_of(f))}  extra")
        return 0

    dest = a.out or os.path.join(ROOT, "models", repo.split("/")[1])
    picked = [("x", f["path"]) for f in extra if any(x.lower() in f["path"].lower() for x in a.extra)]
    if a.extra and not picked:
        sys.exit(f"hf_fetch: no extra file matches {', '.join(a.extra)} (see --list)")
    if not a.quant and not a.extra:
        return run_tui(repo, rev, quants, extra, dest, a.connections)
    chosen = list(picked)
    if a.quant:
        want = {q.lower() for q in a.quant}
        qs = [("q", q) for q in quants if q.lower() in want]
        missing = want - {q.lower() for _, q in qs}
        chosen += qs
        if missing:
            sys.exit(f"hf_fetch: not in the repository: {', '.join(sorted(missing))} (see --list)")
        if a.mmproj:     # not the .gguf_file extras: the Engram tables alone are 10-38 GB
            chosen += [("x", f["path"]) for f in extra if not f["path"].endswith(".gguf_file")]
    if not chosen:
        print("Nothing selected.")
        return 0

    sel = []
    for kind, v in chosen:
        sel += quants[v] if kind == "q" else [f for f in extra if f["path"] == v]
    return download(repo, rev, sel, dest, a.connections)


if __name__ == "__main__":
    sys.exit(main())
