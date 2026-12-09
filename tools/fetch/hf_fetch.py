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
    if "mmproj" in low or "mtp" in low.split("/")[0] or os.path.basename(low).startswith("mtp"):
        return None
    folder = os.path.dirname(path)
    if folder:  # unsloth-style: UD-Q4_K_XL/Model-UD-Q4_K_XL-00001-of-00003.gguf
        m = QUANT_RE.search(os.path.basename(folder))
        if m:
            return os.path.basename(folder)
    stem = re.sub(r"-\d{5}-of-\d{5}", "", name[:-5])
    ms = list(QUANT_RE.finditer(stem))
    return ms[-1].group(1) if ms else stem


def group(files):
    quants, extra = OrderedDict(), []
    for f in files:
        p = f["path"]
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


def pick_tui(repo, quants, extra):
    from textual.app import App
    from textual.binding import Binding
    from textual.widgets import Footer, Header, SelectionList, Static

    items = [(f"{q:<22} {gib(sum(size_of(f) for f in fs))}  ({len(fs)} file{'s' if len(fs) > 1 else ''})", ("q", q))
             for q, fs in quants.items()]
    items += [(f"{f['path']:<22} {gib(size_of(f))}  (extra)", ("x", f["path"])) for f in extra]

    class Pick(App):
        TITLE = f"hf_fetch - {repo}"
        # priority: the SelectionList would otherwise take Enter as a toggle, like Space
        BINDINGS = [Binding("enter,d", "go", "Download ticked", priority=True),
                    Binding("q,escape", "quit", "Quit")]

        def compose(self):
            yield Header()
            yield Static("Space ticks a quantization, Enter (or d) downloads the ticked ones, q quits.")
            self.sel = SelectionList(*items)
            yield self.sel
            self.tot = Static("")
            yield self.tot
            yield Footer()

        def on_selection_list_selected_changed(self, _):
            n = 0
            for kind, v in self.sel.selected:
                n += sum(size_of(f) for f in quants[v]) if kind == "q" else size_of(next(f for f in extra if f["path"] == v))
            self.tot.update(f"Selected: {len(self.sel.selected)}, total {gib(n).strip()}")

        def action_go(self):
            self.exit(list(self.sel.selected))

    return Pick().run() or []


def download(repo, rev, files, dest, conns):
    if not shutil.which("aria2c"):
        sys.exit("hf_fetch: aria2c not found (install the aria2 package)")
    os.makedirs(dest, exist_ok=True)
    lines = []
    for f in files:
        p = f["path"]
        url = f"{HF}/{repo}/resolve/{urllib.parse.quote(rev, safe='')}/{urllib.parse.quote(p)}"
        lines += [url, f"  dir={os.path.join(dest, os.path.dirname(p))}", f"  out={os.path.basename(p)}"]
    listfile = os.path.join(dest, ".hf_fetch.aria2")
    with open(listfile, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    cmd = ["aria2c", "-c", "-x", str(conns), "-s", str(conns), "-j", "1", "-k", "8M",
           "--file-allocation=none", "--auto-file-renaming=false", "--console-log-level=warn",
           "--summary-interval=0", "-i", listfile]
    tok = os.environ.get("HF_TOKEN")
    if tok:
        cmd += ["--header", f"Authorization: Bearer {tok}"]
    total = sum(size_of(f) for f in files)
    print(f"Downloading {len(files)} file(s), {gib(total).strip()}, into {dest} ({conns} connections)")
    rc = subprocess.call(cmd)
    if rc == 0:
        os.remove(listfile)
        bad = [f["path"] for f in files if size_of(f) and os.path.getsize(os.path.join(dest, f["path"])) != size_of(f)]
        if bad:
            print("Size mismatch: " + ", ".join(bad))
            return 1
        print("Done.")
    return rc


def main():
    ap = argparse.ArgumentParser(description="Download GGUF quantizations from Hugging Face into models/ with aria2c.")
    ap.add_argument("repo", help="https://huggingface.co/OWNER/NAME or OWNER/NAME")
    ap.add_argument("-q", "--quant", action="append", default=[], help="quantization to download, no checklist (repeatable)")
    ap.add_argument("--mmproj", action="store_true", help="with -q: also the mmproj (image encoder) files")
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

    if a.quant:
        want = {q.lower() for q in a.quant}
        chosen = [("q", q) for q in quants if q.lower() in want]
        missing = want - {q.lower() for _, q in chosen}
        if missing:
            sys.exit(f"hf_fetch: not in the repository: {', '.join(sorted(missing))} (see --list)")
        if a.mmproj:
            chosen += [("x", f["path"]) for f in extra]
    else:
        chosen = pick_tui(repo, quants, extra)
    if not chosen:
        print("Nothing selected.")
        return 0

    sel = []
    for kind, v in chosen:
        sel += quants[v] if kind == "q" else [f for f in extra if f["path"] == v]
    dest = a.out or os.path.join(ROOT, "models", repo.split("/")[1])
    return download(repo, rev, sel, dest, a.connections)


if __name__ == "__main__":
    sys.exit(main())
