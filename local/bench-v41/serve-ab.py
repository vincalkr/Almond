#!/usr/bin/env python3
"""serve-ab.py TAG MODEL - three requests through the running server (127.0.0.1:8150): a short prompt, ~18K and ~64K
tokens of this repository's docs (a random session number first, so no cached prefix is reused), 300 tokens out,
temperature 0, thinking off; prints the server's own prompt / decode timings (/v1/status last_timings).  Used for the
DeepSeek 1214 pack comparisons (2026-12-17/18), two packs alternated by a shell loop."""
import glob, json, os, random, sys, urllib.request
URL = "http://127.0.0.1:8150"
root = __file__.rsplit("/local/", 1)[0] + "/"
text = "".join(open(f, errors="ignore").read() for f in sorted(glob.glob(root + "docs/**/*.md", recursive=True)))
model = sys.argv[2]
only = os.environ.get("ONLY", "")   # e.g. ONLY=18k: a quick run with that prompt alone
for chars, tag in ((400, "short"), (60000, "18k"), (200000, "64k")):
    if only and tag not in only.split(","):
        continue
    body = {"model": model, "max_tokens": 300, "temperature": 0,
            "messages": [{"role": "user", "content": "Session %d.\n" % random.randrange(10**9) + text[:chars] + "\n\nWrite a long, detailed summary of the text above."}],
            "reasoning_effort": "none"}
    r = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    json.load(urllib.request.urlopen(r, timeout=7200))
    st = json.load(urllib.request.urlopen(URL + "/v1/status")).get("last_timings") or {}
    print(sys.argv[1], tag, st.get("prompt_n"), "prefill", st.get("prompt_per_second"), "decode", st.get("predicted_n"), st.get("predicted_per_second"), flush=True)
