#!/usr/bin/env bash
# Strata fork 2026-12-01 (strata-exl3-1201), same measurement as 2026-11-30's exl3 rows, cards at factory settings
S=/run/media/vincenzo/Dati/projects/other/strata-exl3-1201; A=/run/media/vincenzo/Dati/projects/other/almond; OUT=/run/media/vincenzo/Dati/projects/other/hy4-exl3-measure
B="python3 $A/.claude/worktrees/objective-archimedes-9e97e6/local/hy4-exl3-bench.py"; EXL3=$A/models/hy4-exl3-3.0
wait_up() { for _ in $(seq 1 400); do curl -sf "$1/v1/models" >/dev/null && return 0; kill -0 "$2" 2>/dev/null || return 1; sleep 3; done; return 1; }
stop() { kill "$1" 2>/dev/null; for _ in $(seq 1 60); do kill -0 "$1" 2>/dev/null || break; sleep 1; done; for _ in $(seq 1 30); do pgrep -x strata-hy4 >/dev/null || return 0; sleep 1; done; }
exl3() { local tag=$1 fl=$2; shift 2; echo "== $(date +%T) $tag"
  (cd "$S" && exec .venv/bin/python tools/serve_hy4.py --model-dir "$EXL3" --port 8085 --log "$OUT/$tag-engine.log" $fl) > "$OUT/$tag-server.log" 2>&1 &
  local p=$!; if wait_up http://127.0.0.1:8085 $p; then $B http://127.0.0.1:8085 "$tag" "$@" >> "$OUT/results-1201.jsonl"; else echo "$tag did not come up"; fi; stop $p; }
for rep in 1 2; do
  exl3 "s1201-dfly-$rep" "--gpu 0 --peer 1" decode prefill:8192
  exl3 "s1201-nodraft-$rep" "--gpu 0 --peer 1 --no-draft" decode
done
echo done
