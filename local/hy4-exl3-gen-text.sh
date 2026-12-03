#!/usr/bin/env bash
# full greedy text of one prompt through a config's server
A=/run/media/vincenzo/Dati/projects/other/almond; OUT=/run/media/vincenzo/Dati/projects/other/hy4-exl3-measure; cfg=$1; tag=$2
(cd $A && exec .venv/bin/python tools/hy4/serve/serve_hy4.py --engine almond --config $OUT/$cfg --port 8150) > $OUT/$tag-server.log 2>&1 &
p=$!; for _ in $(seq 1 300); do curl -sf http://127.0.0.1:8150/v1/models >/dev/null && break; sleep 3; done
curl -s http://127.0.0.1:8150/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"hy4-flash","messages":[{"role":"user","content":"Write a Python LRU cache class with tests."}],"max_tokens":400,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' | python3 -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'])" > $OUT/$tag.txt
kill $p; for _ in $(seq 1 60); do kill -0 $p 2>/dev/null || break; sleep 1; done; for _ in $(seq 1 30); do pgrep -x almond-engine >/dev/null || break; sleep 1; done
