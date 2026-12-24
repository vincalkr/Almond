"""serve/start_log.py - engine startup narration, log tail/hints, conversation cache log parsing, and batch trace."""
import collections
import os
import re
import shutil
import sys
import threading
import time

ENGINE_REQUEST = re.compile(
    # "+ 12288 of 98179 read": a request cancelled while its prompt was read (#471)
    r"prompt (?P<prompt>\d+) tokens = (?P<reused>\d+) reused \+ \d+(?: of \d+)? read in (?P<read>[\d.]+) ms "
    r"\((?P<pp>[\d.]+) tok/s\), "
    r"(?P<gen>\d+) generated in (?P<gen_ms>[\d.]+) ms \((?P<tg>[\d.]+) tok/s\)")


_echoing: set[str] = set()      # the logs echo_requests already follows (restart() runs AlmondEngine.__init__ again)

DRAFT_HEAD_FAIL = "the draft head does not fit"
DRAFT_HEAD_HINT = ("a smaller draft vocabulary needs less VRAM: --draft-vocab cyrillic (English, code and the Cyrillic "
                   "script) or --draft-vocab en (English and code, ~215 MiB less than the default). Start once with "
                   "it - START-HERE.bat --draft-vocab en (Windows) or ./setup.sh --draft-vocab en - and the model "
                   "keeps it; or a smaller --context in setup.")


def start_failure_hint(log: str | None, offset: int) -> str:
    """#474: what to change when the engine stopped at the start because the MTP draft head did not fit the VRAM
    left: the engine's own `almond mtp:` lines after that failure (0.1.36+: what it needs, what is free, the smaller
    subsets), else the same advice in words for an older engine.  "" for any other failure: the log says why."""
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""
    if DRAFT_HEAD_FAIL not in text:
        return ""
    said = [x.strip()[len("almond mtp: "):] for x in text.splitlines()
            if x.strip().startswith("almond mtp: ") and ("draft head over" in x or "hint:" in x)]
    return ". mtp: " + DRAFT_HEAD_FAIL + ". " + (" ".join(said) if said else "Hint: " + DRAFT_HEAD_HINT)


def start_log_tail(log: str | None, offset: int, n: int = 20) -> str:
    """#496: the last n lines this start wrote to the engine log, for the error when the engine ended before READY -
    whatever the failure, the engine's own reason is in them (people posted the traceback without the log).  "" when
    there is no log or nothing in it from this start."""
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(0, 2)
            start = max(offset, f.tell() - 64 * 1024)   # enough for 20 lines, never an earlier start's
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""
    lines = text.splitlines()[1 if start > offset else 0:]   # not a line cut in half
    lines = [x.rstrip() for x in lines if x.strip()][-n:]
    if not lines:
        return ""
    return "\nthe engine log's last lines:\n" + "\n".join("  " + x for x in lines)


def echo_requests(log_path: str, offset: int) -> None:
    """ALMOND_REQUEST_LINES=1: one stdout line per finished request, from the engine's own summary in its log.

    The engine's stderr goes to the log file (the start narrator reads it), so a supervisor that only sees this
    process's output - a tray, llama-swap - has no per-request numbers. This re-states the engine's line with the
    total the two times make: `request prompt P cached C output O prompt_read R ms total S ms prefill X tok/s decode Y
    tok/s` (prompt_read: the time the engine spent reading the prompt's new tokens, not a time to first token).
    """
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.2)
                continue
            m = ENGINE_REQUEST.search(line)
            if m:
                read_ms, gen_ms = float(m["read"]), float(m["gen_ms"])
                print("[almond] request prompt %s cached %s output %s prompt_read %.0f ms total %.0f ms prefill %s "
                      "tok/s decode %s tok/s" % (m["prompt"], m["reused"], m["gen"], read_ms, read_ms + gen_ms, m["pp"],
                                                 m["tg"]), flush=True)


def experts_loading_words(args: list, size: str) -> str:
    """#505: what the start does with the experts, by the engine's flags (generate.cpp's option parsing): a RAM budget
    copies the hottest N GiB into RAM (--resident-budget-gib), the resident low-RAM mode the ones the GPU does not hold
    (--resident-experts), plain --mmap-experts reads them from the model files through the OS file cache (nothing is
    loaded into RAM up front); otherwise all of them go into RAM."""
    if "--resident-budget-gib" in args:
        try:
            n = f"up to {float(args[args.index('--resident-budget-gib') + 1]):g} GiB"
        except (IndexError, ValueError):
            n = "a RAM budget"
        return (f"loading the most-used experts into RAM ({n}; the rest are read from the model files as needed) "
                "and locking part of them for the GPU.")
    if "--resident-experts" in args:
        return (f"loading the experts the GPU does not hold into RAM (of {size}) and locking part of them for the "
                "GPU.")
    if "--mmap-experts" in args:
        return (f"mapping the experts from the model files ({size}, --mmap-experts): they are not loaded into RAM - "
                "the OS file cache reads them as the GPU's expert cache fills and as requests need them.")
    return f"loading the experts into RAM ({size}) and locking part of them for the GPU."


def start_step(line: str):
    """One line of an engine's start log -> the start's step it marks, the same steps whichever model runs: "arena"
    (the experts start going into RAM), "loaded" (they are in, with what), "cache" (the GPU's expert cache, its size),
    "up" (the engine is about to serve).  Each engine words its log its own way (Qwen's src/qwen, GLM's src/glm,
    DeepSeek's src/ds41); None for every other line."""
    # Hy4: the pack's trunk image rebuilt (no saved one for these files and flags)
    if line.startswith("hy4: building the ") and " trunk image " in line:
        return "trunk", line[5:].strip()
    # Qwen
    if "PLE on" in line or "expert arena:" in line or "experts via mmap" in line:   # #505: mapped
        return "arena", ""
    if " loaded " in line and "GiB at" in line:
        return "loaded", line.split(" loaded ", 1)[1].strip()
    if "expert cache " in line and " slots, " in line and "auto" not in line:
        return "cache", line.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
    if "session is up" in line:
        return "up", ""
    # GLM: per card ("glm fast: ROCm0 ..."), its VRAM pool, then its RAM tier warmed
    if line.startswith("glm fast: ") and " expert pool " in line and " slots/layer" in line:
        card, rest = line[10:].split(" ", 1)
        return "cache", f"{card}, " + rest.split(" expert pool ", 1)[1].split(",", 1)[0]
    if line.startswith("glm fast: ") and "warming the expert tiers" in line:
        return "arena", ""
    if line.startswith("glm fast: ") and " tiers warm: " in line:
        card, rest = line[10:].split(" ", 1)
        return "loaded", f"{card}, " + rest.split("tiers warm: ", 1)[1].strip()
    if line.startswith("glm slots: "):
        return "up", ""
    # DeepSeek
    if line.startswith("VRAM: ") and " of expert slots" in line:
        return "cache", line.split("-> ", 1)[-1].split(" (", 1)[0]
    if line.startswith("arena: pinned"):
        return "arena", ""
    if line.startswith("tier: ") and "seeded in" in line:
        return "loaded", line[6:].strip()
    if line.startswith("loaded in ") and " layers" in line:
        return "up", ""
    return None


def narrate_start(log_path: str, offset: int, args: list, done: threading.Event, heartbeat=20.0) -> None:
    """While the engine starts, say in the server window what it is doing, from its log: the start reads tens of GB
    into RAM and locks part of it for the GPU, and on many PCs everything is slow or frozen for a minute or more -
    people closed the window thinking it had hung.  The warning comes at that step, not after it."""
    gb = 0.0
    if "--native" in args:                              # about the size of the experts it will read
        try:
            gb = os.path.getsize(args[args.index("--native") + 1]) / 1e9
        except (OSError, IndexError):
            pass
    size = f"about {gb:.0f} GB" if gb >= 1 else "tens of GB"
    loading = experts_loading_words(args, size)
    t0 = last = time.time()
    said = set()
    tty = sys.stdout.isatty()
    inline = False
    beat = heartbeat if tty else max(heartbeat, 60.0)

    def clear_inline():
        nonlocal inline
        if inline:
            print("\r\x1b[2K", end="", flush=True)
            inline = False

    def say(key, text):
        nonlocal last
        if key not in said:
            said.add(key)
            last = time.time()
            clear_inline()
            print(text, flush=True)

    say("weights", "[almond] starting the engine: reading the model's weights ...")
    phase = "reading model weights"
    pos = offset
    while not done.wait(0.5):
        try:
            with open(log_path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
        except OSError:
            chunk = b""
        if chunk.count(b"\n"):
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                step = start_step(line)
                if step is None:
                    continue
                key, detail = step
                if key == "trunk":
                    phase = "building trunk image"
                    say("trunk", f"[almond] {detail}")
                elif key == "arena":
                    phase = "loading experts into RAM"
                    say("arena", f"[almond] {loading}\n"
                                 "         YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES NOW - this is normal.\n"
                                 "         Please wait and don't close this window; it says ready when it is.")
                elif key == "loaded":
                    phase = "warming GPU cache"
                    say("loaded" + detail, f"[almond] experts loaded: {detail} ({time.time() - t0:.0f} s so far)")
                    m_sp = re.search(r"\((\d+(?:\.\d+)?)\s*GB/s\)", detail)
                    if m_sp and float(m_sp.group(1)) < 2.0:
                        mdir = "models/"
                        for flag in ("-m", "--glm-pack", "--native", "--pack"):
                            if flag in args and args.index(flag) + 1 < len(args):
                                p = args[args.index(flag) + 1]
                                mdir = p if os.path.isdir(p) else (os.path.dirname(p) or mdir)
                                break
                        say("slow_ssd",
                            f"[almond] warning: slow SSD read ({m_sp.group(1)} GB/s). Check/rewrite with:\n"
                            f"         .venv/bin/python tools/disk/model_read_check.py check {mdir}")
                elif key == "cache":
                    phase = "filling GPU expert cache"
                    say("cache" + detail, f"[almond] filling the GPU's expert cache ({detail}) ...")
                elif key == "up":
                    phase = "finalizing startup"
                    say("up", "[almond] almost ready ...")
        if time.time() - last > beat:
            last = time.time()
            elapsed = f"{time.time() - t0:.0f} s"
            if tty:
                print(f"\r\x1b[2K[almond] {phase} ({elapsed}) ...", end="", flush=True)
                inline = True
            else:
                print(f"[almond] {phase} ({elapsed}) - please wait ...", flush=True)
    clear_inline()


class ConvCacheLog:
    """#596: the engine's conversation cache as its log tells it (the engine writes "almond serve: conversation
    cache: parked N tokens ...; parked=P bytes=B evictions=E" and "restored N tokens ...; parked=P bytes=B" to stderr,
    which is the log): read on from where it was last read, from the start of the engine's current run."""
    EVENT = re.compile(r"conversation cache: (parked|skipped|restored) (\d+) tokens.*?parked=(\d+) bytes=(\d+)"
                       r"(?: evictions=(\d+))?")
    DROPPED = re.compile(r"conversation cache: dropped \d+ superseded .*?parked=(\d+)")
    CLEARED = re.compile(r"conversation cache: cleared ")
    # --conversation-disk: "conversation disk: <event> N tokens in X ms; records=R bytes=B budget=G dir=PATH"
    DISK = re.compile(r"conversation disk: (loaded|saved|restored|cleared) (\d+) tokens in [\d.]+ ms; records=(\d+) "
                      r"bytes=(\d+) budget=(\d+) dir=(.*)$")
    READ_MAX = 1 << 20                                  # at most the last MiB of new lines per read

    # a resume, for the server window: "conversation cache: restored N tokens (pool...) in X ms" and
    # "conversation disk: restored N tokens in X ms"
    RESTORED = re.compile(r"conversation (cache|disk): restored (\d+) tokens(?: \(([^)]*)\))? in ([\d.]+) ms")

    def __init__(self):
        self.key, self.pos = None, 0
        self.pending = collections.deque(maxlen=32)   # restores not shown in the server window yet
        self.reset()

    def reset(self):
        self.state = {"parked": 0, "bytes": 0, "evictions": 0, "parks": 0, "restores": 0, "last_event": None,
                      "last_tokens": None, "last_at": None,
                      "disk": {"enabled": False, "dir": None, "records": 0, "bytes": 0, "budget": 0, "saves": 0,
                               "restores": 0, "last_event": None, "last_tokens": None, "last_at": None}}

    def poll(self, path, start) -> dict:
        """The state after the log's new lines; `start` is where the engine's current run began in it."""
        if not path or start is None:
            return self.view()
        if self.key != (path, start):                   # another start of the engine: its cache starts empty
            self.key, self.pos = (path, start), start
            self.reset()
        try:
            size = os.path.getsize(path)
            if size < self.pos:                         # the log was emptied or replaced
                self.pos = 0
            if size - self.pos > self.READ_MAX:
                self.pos = size - self.READ_MAX
            with open(path, "rb") as f:
                f.seek(self.pos)
                data = f.read(size - self.pos)
        except OSError:
            return self.view()
        end = data.rfind(b"\n") + 1                     # whole lines only: the rest is read next time
        self.pos += end
        now = time.time()
        for line in data[:end].decode("utf-8", "replace").splitlines():
            m = self.RESTORED.search(line)
            if m:
                self.pending.append({"from": "disk" if m.group(1) == "disk" else "RAM pool",
                                     "partial": "partial" in (m.group(3) or ""), "tokens": int(m.group(2)),
                                     "ms": float(m.group(4))})
            if "conversation disk:" in line:
                m = self.DISK.search(line)
                if m:
                    d = self.state["disk"]
                    d.update(enabled=True, records=int(m.group(3)), bytes=int(m.group(4)), budget=int(m.group(5)),
                             dir=m.group(6).strip())
                    if m.group(1) in ("saved", "restored", "cleared"):
                        if m.group(1) != "cleared":
                            d["saves" if m.group(1) == "saved" else "restores"] += 1
                        d["last_event"], d["last_tokens"], d["last_at"] = m.group(1), int(m.group(2)), now
                continue
            if "conversation cache:" not in line:
                continue
            if self.CLEARED.search(line):
                self.state.update(parked=0, bytes=0, last_event="cleared", last_tokens=0, last_at=now)
                continue
            m = self.EVENT.search(line)
            if m:
                st = self.state
                st["parked"], st["bytes"] = int(m.group(3)), int(m.group(4))
                if m.group(5) is not None:
                    st["evictions"] = int(m.group(5))
                if m.group(1) != "skipped":
                    st["parks" if m.group(1) == "parked" else "restores"] += 1
                    st["last_event"], st["last_tokens"], st["last_at"] = m.group(1), int(m.group(2)), now
                continue
            m = self.DROPPED.search(line)
            if m:
                self.state["parked"] = int(m.group(1))
        return self.view()

    def view(self) -> dict:
        return {**self.state, "disk": dict(self.state["disk"])}


def conversation_cache_view(info: dict, hist: list, totals: dict, parked: dict) -> dict:
    """#596: the Monitor's Conversation cache card: the parked conversations (the engine's opt-in
    --conversation-cache-mib: budget, slots, what its log says) and how much of the prompts the cache gave back."""
    mib = info.get("conversation_cache_mib")
    last = hist[-1] if hist else None
    return {"enabled": isinstance(mib, int) and mib > 0, "budget_mib": mib if isinstance(mib, int) else None,
            "slots": info.get("conversation_cache_slots"), **parked,
            "requests": len(hist), "requests_reused": sum(1 for r in hist if (r.get("reused") or 0) > 0),
            "reused_tokens": totals.get("reused", 0), "prompt_tokens": totals.get("prompt_tokens", 0),
            "last_reused": last.get("reused") if last else None,
            "last_prompt": last.get("prompt_tokens") if last else None}


def conversation_disk_dir(args: list, cwd: str | None) -> str | None:
    """The engine's --conversation-disk directory (absolute), from its arguments; None when it has none."""
    if "--conversation-disk" not in args:
        return None
    i = args.index("--conversation-disk")
    if i + 1 >= len(args):
        return None
    d = args[i + 1]
    return os.path.normpath(d if os.path.isabs(d) else os.path.join(cwd or os.getcwd(), d))


def clear_conversation_disk(path: str | None) -> int:
    """Delete the saved conversations (the rec-* folders ds41_conv_disk.hpp writes) under path: the engine is not
    running, so nothing writes there.  -> how many were removed."""
    if not path or not os.path.isdir(path):
        return 0
    n = 0
    for name in os.listdir(path):
        p = os.path.join(path, name)
        if name.startswith("rec-") and os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p, ignore_errors=True)
            n += 1
    return n


_BTRACE = bool(os.environ.get("ALMOND_BATCH_TRACE"))


def btrace(*a):
    if _BTRACE:
        print("[batch-trace]", threading.get_ident() % 10000, *a, file=sys.stderr, flush=True)


EOS_IDS = {248044, 248046}   # <|endoftext|>, <|im_end|>: the engine's default --eos-ids


# The engine's own words for a verifier that cannot go on (its GPU waits were released, or an earlier window never
# finished, #267): the process may stay alive and even print DONE, but it must not take another request.
FATAL_PREFIXES = ("ERR verify: timed out at layer ", "ERR verify batch: timed out at layer ",
                  "ERR verify: an earlier window never finished", "ERR verify batch: an earlier window never finished")


