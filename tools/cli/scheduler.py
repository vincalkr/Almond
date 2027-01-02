"""tools/cli/scheduler.py - background shell Jobs and session Schedule helpers for almond_cli."""
from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path


def parse_duration(s: str) -> float:
    """'90s', '10m', '1h30m', '2d', '45' (minutes) -> seconds; ValueError otherwise."""
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s) * 60
    parts = re.findall(r"(\d+(?:\.\d+)?)([smhd])", s)
    if not parts or "".join(a + b for a, b in parts) != s:
        raise ValueError(f"{s}: not a duration (90s, 10m, 1h30m, 2d)")
    return sum(float(a) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[b] for a, b in parts)


def fmt_in(s: float) -> str:
    """How long until: '45s', '28m', '1h58m', '2d3h'."""
    s = max(0, int(s))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    if s < 86400:
        return f"{s // 3600}h{s % 3600 // 60:02d}m"
    return f"{s // 86400}d{s % 86400 // 3600}h"


def fmt_secs(s: float) -> str:
    s = int(s)
    return "".join(f"{v}{u}" for v, u in ((s // 86400, "d"), (s % 86400 // 3600, "h"), (s % 3600 // 60, "m"), (s % 60, "s"))
                   if v) or "0s"


class JobsDone(Exception):
    """Raised in the main thread (SIGUSR1) when a background job ends while the prompt waits; buf: what was typed."""

    def __init__(self, buf: str = ""):
        super().__init__()
        self.buf = buf


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[@-~]")
_ARIA2_PROG_RE = re.compile(
    r"\[#[0-9a-fA-F]+\s+(?P<done>[\d.]+\w*)/(?P<total>[\d.]+\w*)\((?P<pct>\d{1,3})%\)"
    r"(?:\s+CN:\d+)?(?:\s+DL:(?P<speed>[\d.]+\w*))?(?:\s+ETA:(?P<eta>[^\s\]]+))?\]"
)
_ARIA2_FILE_RE = re.compile(r"^FILE:\s*(.+)$")
_FETCH_GET_RE = re.compile(r"^get\s+\S+/([^/\s]+)\s+\(")
_TQDM_PROG_RE = re.compile(
    r"^(?:(?P<label>[^:\r\n]{1,120}):\s*)?(?P<pct>\d{1,3})%\|[^|\r\n]*\|\s*"
    r"(?P<done>[\d.]+\s*[kMGTPEiB]*)/(?P<total>[\d.]+\s*[kMGTPEiB]*)\s*"
    r"\[[^<\]]*(?:<(?P<eta>[^,\]?]+))?(?:,\s*(?P<speed>[^\]]+))?\]"
)
_WGET_BAR_RE = re.compile(
    r"^(?P<label>\S+)\s+(?P<pct>\d{1,3})%\[[=>. ]+\]\s+(?P<done>[\d.,]+[KMGTP]?i?B?)"
    r"(?:\s+(?P<speed>[\d.,]+[KMGTP]?i?B?/s))?(?:\s+eta\s+(?P<eta>[\dhms ]+))?"
)
_WGET_DOT_RE = re.compile(
    r"^\s*(?P<done>\d+[KMG]?)\s+(?:\.+\s+)+(?P<pct>\d{1,3})%\s+(?P<speed>[\d.]+[KMG]?B?(?:/s)?)"
    r"(?:\s+(?P<eta>[\dhms]+))?"
)
_CURL_METER_RE = re.compile(
    r"^\s*(?P<pct>\d{1,3})\s+(?P<total>[\d.]+[kMGTPE]?)\s+\d{1,3}\s+(?P<done>[\d.]+[kMGTPE]?)\s+"
    r"\d+\s+[\d.]+[kMGTPE]?\s+(?P<avg>[\d.]+[kMGTPE]?)\s+[\d.]+[kMGTPE]?\s+"
    r"[\d:-]+\s+[\d:-]+\s+(?P<eta>[\d:-]+)\s+(?P<speed>[\d.]+[kMGTPE]?)"
)
_CURL_HASH_RE = re.compile(r"^[#O=\-\s]+\s+(?P<pct>\d{1,3}(?:\.\d+)?)%$")
_DONE_LINE_RE = re.compile(
    r"(?:download completed|\|OK\s*\||^==\s*step\b|^==\s*done\b|^saved to:)", re.IGNORECASE
)


def _norm_speed(speed: str) -> str:
    s = (speed or "").strip()
    if not s or s == "--":
        return ""
    if s in ("0", "0B"):
        return "0B/s"
    if not s.endswith("/s") and not s.endswith("it/s") and not s.endswith("s/it"):
        return f"{s}/s"
    return s


def _norm_eta(eta: str) -> str:
    e = (eta or "").strip()
    if not e or e in ("--:--:--", "?", "unknown"):
        return ""
    return e


def _is_aria2_framing(line: str) -> bool:
    return (
        line.startswith("FILE:")
        or line.startswith("*** Download Progress Summary")
        or bool(re.fullmatch(r"[-=]{5,}", line))
    )


def parse_job_progress(log_path: str | Path, max_bytes: int = 8192) -> dict | None:
    """Parse active download progress from the tail of a background job log.
    Supports aria2c, tqdm/huggingface_hub, wget, and curl. Returns None when no
    active download is in progress (or after it completed / moved to a new step)."""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            if size == 0:
                return None
            f.seek(max(0, size - max_bytes))
            raw = f.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    cleaned = _ANSI_RE.sub("", raw)
    lines = [ln.strip() for ln in re.split(r"[\r\n]+", cleaned) if ln.strip()]
    if not lines:
        return None

    file_after = ""
    non_framing_after = False
    for idx in range(len(lines) - 1, -1, -1):
        ln = lines[idx]
        mf = _ARIA2_FILE_RE.match(ln)
        if mf:
            file_after = Path(mf.group(1).strip()).name
            continue
        if _DONE_LINE_RE.search(ln):
            return None

        m = _ARIA2_PROG_RE.search(ln)
        if m:
            total = m.group("total")
            pct = int(m.group("pct"))
            if (total == "0B" and pct == 0) or (pct >= 100 and non_framing_after):
                return None
            label = file_after
            if not label:
                for prev in range(idx - 1, -1, -1):
                    pf = _ARIA2_FILE_RE.match(lines[prev])
                    if pf:
                        label = Path(pf.group(1).strip()).name
                        break
                    pg = _FETCH_GET_RE.match(lines[prev])
                    if pg:
                        label = pg.group(1)
                        break
            return {
                "pct": max(0, min(100, pct)),
                "done": m.group("done"),
                "total": total,
                "speed": _norm_speed(m.group("speed") or ""),
                "eta": _norm_eta(m.group("eta") or ""),
                "label": label,
            }

        m = _TQDM_PROG_RE.match(ln)
        if m:
            pct = int(m.group("pct"))
            if pct >= 100 and non_framing_after:
                return None
            return {
                "pct": max(0, min(100, pct)),
                "done": m.group("done").replace(" ", ""),
                "total": m.group("total").replace(" ", ""),
                "speed": _norm_speed(m.group("speed") or ""),
                "eta": _norm_eta(m.group("eta") or ""),
                "label": (m.group("label") or "").strip(),
            }

        m = _WGET_BAR_RE.match(ln)
        if m:
            pct = int(m.group("pct"))
            if pct >= 100 and non_framing_after:
                return None
            return {
                "pct": max(0, min(100, pct)),
                "done": m.group("done"),
                "total": "",
                "speed": _norm_speed(m.group("speed") or ""),
                "eta": _norm_eta(m.group("eta") or ""),
                "label": Path(m.group("label")).name,
            }

        m = _WGET_DOT_RE.match(ln)
        if m:
            pct = int(m.group("pct"))
            if pct >= 100 and non_framing_after:
                return None
            return {
                "pct": max(0, min(100, pct)),
                "done": m.group("done"),
                "total": "",
                "speed": _norm_speed(m.group("speed") or ""),
                "eta": _norm_eta(m.group("eta") or ""),
                "label": "",
            }

        m = _CURL_METER_RE.match(ln)
        if m:
            total = m.group("total")
            pct = int(m.group("pct"))
            if total == "0" or (pct >= 100 and non_framing_after):
                return None
            spd = m.group("speed")
            if spd in ("0", "0.0"):
                spd = m.group("avg")
            return {
                "pct": max(0, min(100, pct)),
                "done": m.group("done"),
                "total": total,
                "speed": _norm_speed(spd),
                "eta": _norm_eta(m.group("eta") or ""),
                "label": "",
            }

        m = _CURL_HASH_RE.match(ln)
        if m:
            pct = int(float(m.group("pct")))
            if pct >= 100 and non_framing_after:
                return None
            return {
                "pct": max(0, min(100, pct)),
                "done": "",
                "total": "",
                "speed": "",
                "eta": "",
                "label": "",
            }

        if not _is_aria2_framing(ln):
            non_framing_after = True

    return None


class Jobs:
    """The agent's background commands, for the whole session (the Agent is rebuilt on /agent, /cd, /load: the jobs
    stay).  Each one's output goes to local/jobs/; a thread waits for it and, when it ends, queues it for the model
    and calls notify (the chat's: it wakes the prompt if it waits)."""
    TAIL = 30

    def __init__(self, jobs_dir: Path | None = None, on_change=None, on_finish_notify=None):
        if jobs_dir is None:
            try:
                from common import client as _client
            except ImportError:
                import client as _client  # type: ignore[no-redef]
            jobs_dir = _client.resolve_root(__file__, parents=2) / "local" / "jobs"
        self.DIR = jobs_dir
        self.on_change = on_change or (lambda: None)
        if on_finish_notify is None:
            import almond_notify
            on_finish_notify = almond_notify.send
        self.on_finish_notify = on_finish_notify
        self.lock, self.jobs, self.done, self.next, self.notify = threading.Lock(), {}, [], 1, None
        self._prog_cache: dict[int, tuple[int, int, dict | None]] = {}
        self.enabled = False

    def start(self, command: str, cwd: Path, env: dict) -> dict:
        self.DIR.mkdir(parents=True, exist_ok=True)
        with self.lock:
            n, self.next = self.next, self.next + 1
        log = self.DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{n}.log"
        fh = open(log, "wb")
        p = subprocess.Popen(["bash", "-c", command], cwd=cwd, stdin=subprocess.DEVNULL, stdout=fh,
                             stderr=subprocess.STDOUT, env=env, start_new_session=True)
        fh.close()
        j = {"id": n, "cmd": command, "p": p, "log": log, "t0": time.time(), "t1": None, "stopped": False}
        with self.lock:
            self.jobs[n] = j
        threading.Thread(target=self._wait, args=(j,), daemon=True).start()
        self.on_change()
        return j

    def _wait(self, j: dict):
        j["p"].wait()
        j["t1"] = time.time()
        if not j["stopped"]:
            self.on_finish_notify(f"Almond: job {j['id']} ended (exit code {j['p'].returncode}, "
                                  f"{fmt_secs(j['t1'] - j['t0'])})", j["cmd"][:300])
        with self.lock:
            if not j["stopped"]:
                self.done.append(j)
        self.on_change()
        if self.notify and not j["stopped"]:
            self.notify()

    def tail(self, j: dict, lines: int) -> str:
        try:
            with open(j["log"], "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 200 * lines - 4096))
                text = f.read().decode(errors="replace")
        except OSError as e:
            return f"[its output: {e}]"
        return "\n".join(text.rstrip().splitlines()[-lines:])

    def state(self, j: dict) -> str:
        if j["t1"] is None:
            return f"running for {time.time() - j['t0']:.0f} s"
        how = "stopped" if j["stopped"] else f"exit code {j['p'].returncode}"
        return f"{how} after {j['t1'] - j['t0']:.0f} s"

    def get(self, n) -> dict:
        j = self.jobs.get(int(n))
        if j is None:
            raise ValueError(f"no background job {n}")
        return j

    def stop(self, n) -> dict:
        j = self.get(n)
        with self.lock:
            if j in self.done:
                self.done.remove(j)
            elif j["t1"] is not None:
                return j
            j["stopped"] = True
        if j["p"].poll() is None:
            try:
                os.killpg(j["p"].pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        j["p"].wait()
        j["t1"] = j["t1"] or time.time()
        self.on_change()
        return j

    def running(self) -> list:
        return [j for j in self.jobs.values() if j["t1"] is None]

    def has_done(self) -> bool:
        return bool(self.done)

    def notes(self) -> str:
        with self.lock:
            done, self.done = self.done, []
        out = []
        for j in done:
            out.append(f"[background job {j['id']} ended: {self.state(j)}]\n$ {j['cmd']}\n{self.tail(j, self.TAIL)}\n"
                       f"[its full output: {j['log']}]")
        return "\n\n".join(out)

    def progress(self, j: dict) -> dict | None:
        log = j.get("log")
        if not log or j.get("t1") is not None:
            return None
        try:
            st = os.stat(log)
        except OSError:
            return None
        jid = j["id"]
        with self.lock:
            cached = self._prog_cache.get(jid)
            if cached and cached[0] == st.st_size and cached[1] == st.st_mtime_ns:
                return cached[2]
        prog = parse_job_progress(log)
        with self.lock:
            self._prog_cache[jid] = (st.st_size, st.st_mtime_ns, prog)
        return prog

    def listing(self) -> str:
        if not self.jobs:
            return ""
        return "\n".join(f"job {j['id']}: {self.state(j)}: {j['cmd'].splitlines()[0][:100]}" for j in self.jobs.values())


class Schedule:
    """/schedule's tasks, for this chat session only (nothing on disk): a prompt sent as a new turn once at a time,
    after a delay, or every interval.  A due task waits for the prompt (it never cuts into an answer); notify wakes
    the prompt as a job's end does."""

    WHEN = re.compile(r"(?:in\s+)?(?P<dur>\d[\dsmhd.]*)|every\s+(?P<every>\d[\dsmhd.]*)"
                      r"|(?:(?P<tm1>tomorrow)\s+)?at\s+(?:(?P<date>\d{4}-\d\d-\d\d)\s+)?(?P<hm>\d{1,2}:\d\d)"
                      r"(?:\s+(?P<tm2>tomorrow))?")

    def __init__(self, on_change=None, width_fn=None, colors=None):
        self.on_change = on_change or (lambda: None)
        self.width_fn = width_fn or (lambda: 80)
        self.colors = colors or {}
        self.lock, self.tasks, self.next, self.notify = threading.Lock(), {}, 1, None
        self.timer = None

    def _c(self, name: str) -> str:
        return self.colors.get(name, "")

    def add(self, spec: str) -> dict:
        spec = spec.strip()
        m = self.WHEN.match(spec)
        if not m or (m.end() < len(spec) and not spec[m.end()].isspace()):
            raise ValueError(f"{spec.split(' ')[0]}: not a time (10m, every 2h, at 14:30, at 9:00 tomorrow, "
                             "at 2026-12-01 9:00)")
        return self.add_when(spec[:m.end()], spec[m.end():])

    def add_when(self, when: str, prompt: str) -> dict:
        m = self.WHEN.fullmatch(when.strip())
        if not m:
            raise ValueError(f"{when}: not a time (10m, every 2h, at 14:30, at 9:00 tomorrow, at 2026-12-01 9:00)")
        every = None
        if m["every"]:
            every = parse_duration(m["every"])
            if every < 10:
                raise ValueError("every: at least 10s")
            t = time.time() + every
        elif m["hm"]:
            h, mi = (int(x) for x in m["hm"].split(":"))
            if not (0 <= h < 24 and 0 <= mi < 60):
                raise ValueError(f"{m['hm']}: not a time (HH:MM)")
            if m["date"]:
                try:
                    y, mo, d = (int(x) for x in m["date"].split("-"))
                    t = time.mktime((y, mo, d, h, mi, 0, 0, 0, -1))
                except (ValueError, OverflowError):
                    raise ValueError(f"{m['date']}: not a date (YYYY-MM-DD)")
                if t <= time.time():
                    raise ValueError(f"{m['date']} {m['hm']} is past")
            else:
                lt = time.localtime()
                t = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, h, mi, 0, 0, 0, -1))
                if m["tm1"] or m["tm2"]:
                    lt = time.localtime(t + 86400)
                    t = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, h, mi, 0, 0, 0, -1))
                elif t <= time.time():
                    t += 86400
        else:
            t = time.time() + parse_duration(m["dur"])
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("no prompt")
        with self.lock:
            n, self.next = self.next, self.next + 1
            task = {"id": n, "prompt": prompt, "at": t, "every": every, "runs": 0}
            self.tasks[n] = task
        self._arm()
        self.on_change()
        return task

    def stop(self, arg: str) -> list:
        with self.lock:
            ids = list(self.tasks) if arg in ("all", "") else [int(x) for x in arg.split() if x.isdigit()]
            gone = [self.tasks.pop(i) for i in ids if i in self.tasks]
        self._arm()
        self.on_change()
        return gone

    def due(self) -> list:
        now, out = time.time(), []
        with self.lock:
            for task in sorted(self.tasks.values(), key=lambda x: x["at"]):
                if task["at"] <= now:
                    out.append(task)
                    task["runs"] += 1
                    if task["every"]:
                        while task["at"] <= now:
                            task["at"] += task["every"]
                    else:
                        del self.tasks[task["id"]]
        if out:
            self._arm()
            self.on_change()
        return out

    def has_due(self) -> bool:
        with self.lock:
            return any(x["at"] <= time.time() for x in self.tasks.values())

    def _arm(self):
        with self.lock:
            if self.timer:
                self.timer.cancel()
            self.timer = None
            if self.tasks:
                wait = max(0.0, min(x["at"] for x in self.tasks.values()) - time.time())
                self.timer = threading.Timer(wait + 0.05, self._fire)
                self.timer.daemon = True
                self.timer.start()

    def _fire(self):
        if self.notify:
            self.notify()

    def plain(self) -> str:
        with self.lock:
            tasks = sorted(self.tasks.values(), key=lambda x: x["at"])
        return "scheduled tasks:\n" + "\n".join(
            f"{x['id']}: next {time.strftime('%Y-%m-%d %H:%M', time.localtime(x['at']))}"
            + (f", every {fmt_secs(x['every'])} ({x['runs']} runs so far)" if x["every"] else "") + f": {x['prompt']}"
            for x in tasks) if tasks else "no scheduled tasks"

    @staticmethod
    def when(task: dict) -> str:
        lt, now = time.localtime(task["at"]), time.localtime()
        if lt.tm_yday == now.tm_yday and lt.tm_year == now.tm_year:
            day = ""
        elif task["at"] - time.time() < 2 * 86400 and (lt.tm_yday - now.tm_yday) % 366 == 1:
            day = "tomorrow "
        else:
            day = time.strftime("%a %-d %b ", lt)
        return day + time.strftime("%H:%M", lt)

    @staticmethod
    def icon(task: dict) -> str:
        return "↻" if task["every"] else "◷"

    def line(self, task: dict) -> str:
        c = self._c
        rep = f" {c('GRAY')}·{c('RESET')} every {fmt_secs(task['every'])}" if task["every"] else ""
        return (f"  {c('YELLOW')}{self.icon(task)}{c('RESET')} {c('BOLD')}task {task['id']}{c('RESET')} "
                f"{c('GRAY')}·{c('RESET')} {self.when(task)} {c('DIM')}(in {fmt_in(task['at'] - time.time())}){c('RESET')}"
                f"{rep}  {c('GRAY')}/schedule stop {task['id']}{c('RESET')}")

    def text(self) -> str:
        c = self._c
        with self.lock:
            tasks = sorted(self.tasks.values(), key=lambda x: x["at"])
        if not tasks:
            return f"  {c('GRAY')}◷ no scheduled tasks{c('RESET')}  {c('DIM')}(/schedule 10m PROMPT, at 14:30, every 2h){c('RESET')}"
        rows = []
        for x in tasks:
            rep = f"every {fmt_secs(x['every'])}" + (f" · {x['runs']}×" if x["runs"] else "") if x["every"] else "once"
            rows.append((str(x["id"]), self.icon(x), self.when(x), "in " + fmt_in(x["at"] - time.time()), rep,
                         " ".join(x["prompt"].split())))
        w = [max(len(r[k]) for r in rows) for k in range(5)]
        room = max(20, self.width_fn() - (w[0] + w[2] + w[3] + w[4] + 16))
        out = [f"  {c('YELLOW')}{c('BOLD')}scheduled tasks{c('RESET')} {c('GRAY')}({len(tasks)}; /schedule stop N|all){c('RESET')}"]
        for n, ic, when, inn, rep, p in rows:
            p = p if len(p) <= room else p[:room - 1] + "…"
            out.append(f"  {c('GRAY')}{n:>{w[0]}}{c('RESET')}  {c('YELLOW')}{ic}{c('RESET')} {c('BOLD')}{when:<{w[2]}}{c('RESET')}  "
                       f"{c('DIM')}{inn:<{w[3]}}{c('RESET')}  {c('CYAN') if rep != 'once' else c('GRAY')}{rep:<{w[4]}}{c('RESET')}  {p}")
        return "\n".join(out)

    def banner(self, task: dict) -> str:
        c = self._c
        rep = f" · every {fmt_secs(task['every'])} · run {task['runs']}" if task["every"] else ""
        head = f"⏰ scheduled task {task['id']}{rep} · {time.strftime('%H:%M')} "
        rule = "─" * max(0, min(self.width_fn(), 100) - len(head) - 3)
        body = "\n".join("  " + x for x in task["prompt"].splitlines()[:6])
        return f"\n{c('YELLOW')}── {c('BOLD')}{head}{c('RESET')}{c('YELLOW')}{rule}{c('RESET')}\n{c('DIM')}{body}{c('RESET')}"
