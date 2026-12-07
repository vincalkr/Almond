#!/usr/bin/env python3
"""Cold read speed of the model files, and an in-place rewrite of the slow ones.

Some SSDs (measured on this machine's Lexar NM1090 PRO) read data that has sat for weeks far slower than fresh data:
the GLM 5.3 Flash GGUF, written a month earlier, read at 0.9-1.9 GB/s with O_DIRECT, a fresh copy of the same bytes
at 9-13 GB/s. An engine's warm-up from a cold page cache then crawls (GLM: 230 s instead of 10). Rewriting a file in
place with its own bytes puts it in fresh cells and brings the speed back (GLM: 12.3-13.4 GB/s after).

  check  [PATH ...]   O_DIRECT reads of a few regions per file (bypasses the page cache), GB/s per file; with no
                      PATH every file of 1 GB or more under models/. Offers to rewrite the slow ones.
  rewrite PATH ...    rewrite in place: each 16 MB block read, written back to the same offset, read back and
                      compared; stops at the first difference. Refuses a file some process has open.

docs/DISK.md has the measurements.
"""

import argparse
import mmap
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BLOCK = 16 << 20
ALIGN = 4096


def model_files(root, min_bytes):
    seen, out = set(), []
    for d, _, names in os.walk(root, followlinks=True):
        for n in names:
            p = os.path.join(d, n)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if st.st_size < min_bytes or (st.st_dev, st.st_ino) in seen or not os.path.isfile(p):
                continue
            seen.add((st.st_dev, st.st_ino))
            out.append(os.path.realpath(p))
    return sorted(out)


def open_by(path):
    """pids that hold the file open (those we may read in /proc)."""
    real, pids = os.path.realpath(path), []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        fd_dir = f"/proc/{pid}/fd"
        try:
            for fd in os.listdir(fd_dir):
                try:
                    if os.readlink(os.path.join(fd_dir, fd)) == real:
                        pids.append(int(pid))
                        break
                except OSError:
                    pass
        except OSError:
            pass
    return [p for p in pids if p != os.getpid()]


class Buffers(threading.local):
    def get(self, n):
        if getattr(self, "bufs", None) is None:
            self.bufs = [mmap.mmap(-1, BLOCK) for _ in range(n)]   # page aligned, as O_DIRECT needs
        return self.bufs


def read_region(fd, start, length, threads):
    """GB/s of an O_DIRECT read of [start, start + length) in BLOCK pieces over `threads` threads."""
    start &= ~(ALIGN - 1)
    offs = list(range(start, start + length, BLOCK))
    local = Buffers()

    def one(off):
        return os.preadv(fd, [local.get(1)[0]], off)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(threads) as ex:
        got = sum(ex.map(one, offs))
    return got / 1e9 / max(1e-9, time.perf_counter() - t0)


def check_file(path, regions, region_gb, threads):
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        length = min(int(region_gb * 1e9), size)
        length -= length % BLOCK or 0
        length = max(length, BLOCK)
        n = max(1, min(regions, size // length))
        span = max(0, size - length)
        speeds = [read_region(fd, (span * i // max(1, n - 1)) if n > 1 else 0, length, threads) for i in range(n)]
    finally:
        os.close(fd)
    return speeds


def rewrite_file(path, threads):
    size = os.path.getsize(path)
    nfull = size // BLOCK
    fd = os.open(path, os.O_RDWR | os.O_DIRECT)
    local = Buffers()
    done, bad, lock = [0], [], threading.Lock()
    t0 = time.perf_counter()
    last = [-1]

    def one(i):
        if bad:
            return
        a, b = local.get(2)
        off = i * BLOCK
        ok = (os.preadv(fd, [a], off) == BLOCK and os.pwritev(fd, [a], off) == BLOCK
              and os.preadv(fd, [b], off) == BLOCK and memoryview(a) == memoryview(b))
        with lock:
            if not ok:
                bad.append(i)
                return
            done[0] += 1
            pct = 100 * done[0] // max(1, nfull)
            if pct // 10 != last[0] // 10:
                last[0] = pct
                s = time.perf_counter() - t0
                print(f"  {pct:3d}%  {done[0] * BLOCK / 1e9:6.1f} of {size / 1e9:.1f} GB  {s:5.0f} s", flush=True)

    try:
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(one, range(nfull)))
        if bad:
            raise RuntimeError(f"block {bad[0]} (offset {bad[0] * BLOCK}) did not read back equal; stopped there")
        tail = size - nfull * BLOCK
        if tail:   # the piece past the last whole block, through the page cache
            with open(path, "r+b") as f:
                f.seek(nfull * BLOCK)
                data = f.read(tail)
                f.seek(nfull * BLOCK)
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
                f.seek(nfull * BLOCK)
                if f.read(tail) != data:
                    raise RuntimeError("the file's tail did not read back equal")
        os.fsync(fd)
    finally:
        os.close(fd)
    return time.perf_counter() - t0


def ask(q):
    try:
        return input(q).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def do_rewrite(paths, threads, yes):
    for p in paths:
        pids = open_by(p)
        if pids:
            print(f"skip {p}: open by pid {', '.join(map(str, pids))} (stop that server first)")
            continue
        if not yes and not ask(f"rewrite {p} in place ({os.path.getsize(p) / 1e9:.1f} GB)? [y/N] "):
            continue
        print(f"rewriting {p}")
        try:
            s = rewrite_file(p, threads)
        except (OSError, RuntimeError) as e:
            print(f"  FAILED: {e}")
            return 1
        print(f"  done in {s:.0f} s, every block read back equal")
        sp = check_file(p, 4, 1.0, threads)
        print(f"  now {statistics.median(sp):.2f} GB/s (median of {len(sp)} regions)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="measure cold read speed")
    c.add_argument("paths", nargs="*")
    c.add_argument("--min-gb", type=float, default=1.0, help="with no PATH: files of at least this size (1)")
    c.add_argument("--regions", type=int, default=6, help="regions read per file, spread over it (6)")
    c.add_argument("--region-gb", type=float, default=1.0, help="GB read per region (1)")
    c.add_argument("--slow", type=float, default=4.0, help="median GB/s below which a file is slow (4)")
    c.add_argument("--threads", type=int, default=8)
    c.add_argument("--rewrite", action="store_true", help="offer to rewrite the slow files (asks per file)")
    c.add_argument("--yes", action="store_true", help="with --rewrite: do not ask")
    r = sub.add_parser("rewrite", help="rewrite files in place")
    r.add_argument("paths", nargs="+")
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--yes", action="store_true", help="do not ask")
    a = ap.parse_args()

    if a.cmd == "rewrite":
        return do_rewrite([os.path.realpath(p) for p in a.paths], a.threads, a.yes)

    paths = [os.path.realpath(p) for p in a.paths] or model_files(os.path.join(ROOT, "models"), int(a.min_gb * 1e9))
    if not paths:
        print("no files")
        return 1
    print(f"O_DIRECT reads, {a.regions} regions of {a.region_gb:g} GB per file, {a.threads} threads; "
          f"slow below {a.slow:g} GB/s")
    slow = []
    for p in paths:
        rel = os.path.relpath(p, ROOT) if p.startswith(ROOT) else p
        pids = open_by(p)
        try:
            sp = check_file(p, a.regions, a.region_gb, a.threads)
        except OSError as e:
            print(f"  {rel}: {e}")
            continue
        med = statistics.median(sp)
        age = (time.time() - os.path.getmtime(p)) / 86400
        flag = "SLOW" if med < a.slow else "ok"
        note = f"  (open by pid {','.join(map(str, pids))}: a running engine skews it)" if pids else ""
        print(f"  {flag:4s} {med:6.2f} GB/s (min {min(sp):5.2f}, max {max(sp):5.2f})  "
              f"{os.path.getsize(p) / 1e9:7.1f} GB  written {age:4.0f} days ago  {rel}{note}", flush=True)
        if med < a.slow:
            slow.append(p)
    if not slow:
        print("no slow files")
        return 0
    print(f"{len(slow)} slow, {sum(os.path.getsize(p) for p in slow) / 1e9:.1f} GB; "
          f"rewrite with: tools/disk/model_read_check.py rewrite PATH (or check --rewrite)")
    if a.rewrite:
        return do_rewrite(slow, a.threads, a.yes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
