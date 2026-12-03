#!/usr/bin/env bash
# decode/prefill through the server: hybrid EXL3 experts (MTP, no MTP) and Maya-S, all at 32K
A=/run/media/vincenzo/Dati/projects/other/almond; OUT=/run/media/vincenzo/Dati/projects/other/hy4-exl3-measure
B="python3 /run/media/vincenzo/Dati/projects/other/almond/.claude/worktrees/objective-archimedes-9e97e6/local/hy4-exl3-bench.py"
one() { tag=$1; cfg=$2; shift 2; echo "== $(date +%T) $tag"
  (cd $A && exec .venv/bin/python tools/hy4/serve/serve_hy4.py --engine almond --config $OUT/$cfg --port 8150) > $OUT/$tag-server.log 2>&1 &
  p=$!; for _ in $(seq 1 300); do curl -sf http://127.0.0.1:8150/v1/models >/dev/null && break; kill -0 $p 2>/dev/null || break; sleep 3; done
  $B http://127.0.0.1:8150 $tag "$@" >> $OUT/results-mix.jsonl
  kill $p; for _ in $(seq 1 60); do kill -0 $p 2>/dev/null || break; sleep 1; done
  for _ in $(seq 1 30); do pgrep -x almond-engine >/dev/null || break; sleep 1; done; }
one mix-mtp mix-mtp.json decode prefill:8192
one maya32-mtp maya32-mtp.json decode prefill:8192
one mix-nomtp mix-nomtp.json decode
echo done
