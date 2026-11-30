#!/usr/bin/env python3
"""Hy4-flash speed through a running OpenAI-compatible server (Almond's or the Strata EXL3 fork's).

  decode: greedy, reasoning off, 512 tokens, one code and one prose prompt; tok/s = (tokens - 1) / (last - first
          streamed token), so the prompt is not in it.  Usage's completion_tokens is the count.
  prefill: a real-text prompt (the repo text the hy4 perplexity uses) cut to about N tokens, a fresh nonce first so no
          prefix cache applies, max_tokens 1; tok/s = prompt_tokens / time to the first streamed token.

    python3 local/hy4-exl3-bench.py URL tag [decode] [prefill:8192,65536]     -> one JSON line per run on stdout
"""
import json
import pathlib
import sys
import time
import urllib.request
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS = ["docs/hy4/GGUF_NOTES.md", "docs/hy4/SPEED_WORK.md", "HANDOVER.md",
          "src/hy4/hy4_engine.cpp", "src/hy4/hy4_moe.cpp", "tools/router/almond_router.py"]
PROMPTS = {
    "code": "Write a complete Python module implementing a thread-safe LRU cache with per-entry time-to-live, "
            "a decorator that uses it, and unittest tests for eviction, expiry and concurrent access. "
            "Only the code, no explanation.",
    "prose": "Write a long essay, about 800 words, on how the printing press changed Europe between 1450 and 1600: "
             "literacy, religion, science and politics. Plain prose, no headings, no lists.",
}


def stream(url, body):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    times, usage, text = [], None, []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    times.append(time.perf_counter() - t0)
                    text.append(piece)
    return times, usage, "".join(text)


def main():
    url, tag = sys.argv[1].rstrip("/"), sys.argv[2]
    what = sys.argv[3:] or ["decode", "prefill:8192"]
    corpus = "\n".join((ROOT / p).read_text(encoding="utf-8", errors="replace") for p in CORPUS)
    for w in what:
        if w == "decode":
            for name, p in PROMPTS.items():
                body = {"messages": [{"role": "user", "content": p}], "max_tokens": 512, "temperature": 0,
                        "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}}
                times, usage, text = stream(url, body)
                n = (usage or {}).get("completion_tokens") or len(times)
                span = times[-1] - times[0] if len(times) > 1 else float("nan")
                print(json.dumps({"tag": tag, "run": "decode-" + name, "tokens": n, "pieces": len(times),
                                  "ttft_s": round(times[0], 3), "tok_s": round((n - 1) / span, 2),
                                  "head": text[:80]}), flush=True)
        elif w.startswith("prefill:"):
            for n in [int(x) for x in w.split(":", 1)[1].split(",")]:
                chars = int(n * 3.3)     # about 3.3 characters a token on this text; usage gives the real count
                msg = "[%s]\n%s\n\nSummarize the text above in one sentence." % (uuid.uuid4().hex, corpus[:chars])
                body = {"messages": [{"role": "user", "content": msg}], "max_tokens": 1, "temperature": 0,
                        "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}}
                t0 = time.perf_counter()
                times, usage, _ = stream(url, body)
                total = time.perf_counter() - t0
                pt = (usage or {}).get("prompt_tokens")
                first = times[0] if times else total
                print(json.dumps({"tag": tag, "run": "prefill-%d" % n, "prompt_tokens": pt, "ttft_s": round(first, 2),
                                  "tok_s": round(pt / first, 1) if pt else None}), flush=True)


if __name__ == "__main__":
    main()
