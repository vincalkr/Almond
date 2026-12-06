# ./almond --monitor

`./almond --monitor` shows what a running server does, refreshed every second: a Textual app in a terminal
(`tools/cli/monitor_tui.py`), the old text with `--plain` or when the output is not a terminal. It only reads the
server's `GET /metrics` (and `/health`, `/v1/models` while the router has no model loaded); it never starts or loads
anything.

Keys: `q` quits, `p` pauses, `r` refreshes now, `e` switches between the requests and the expert map, `c` switches the
map between "since the start" and "since the last request".

## What it shows

- The state (reading the prompt, generating, idle, queued requests) and the context used against the window.
- engine: experts in VRAM, drafts, images, the conversation cache, the totals since the server started.
- hardware: each GPU (use, VRAM, temperature, power), PCIe, CPU, RAM, disk.
- hardware errors since the start (below).
- A minute of history for prefill tok/s, decode tok/s, GPU use, PCIe to the GPU, disk reads and CPU (the server's
  telemetry keeps it, `serve/telemetry.py`).
- The last requests: prompt, reused, output, prefill and decode tok/s, drafts accepted, the share of expert routes
  served from VRAM and the count of experts served from VRAM / RAM / file with the MB read from files. A column is `-`
  when the engine does not report it (hy4 and Inkling do not report the expert tiers on their DONE line; the prefill
  rate is then the prompt tokens not reused over the prompt time).
- The engines' conversation caches on disk (read again every 10 s).

## Hardware errors

`serve/hw_errors.py`, started with the server's telemetry: a thread reads the kernel's journal (`journalctl -k`, from a
cursor, every 10 s) and counts the lines since the server started that match:

| kind | kernel lines |
|---|---|
| GPU / VRAM | amdgpu ring timeouts, GPU resets, page faults, RAS / ECC lines |
| CPU | machine checks (`mce:`, `Hardware Error`) |
| RAM | EDAC lines |
| disk / SSD | I/O errors, NVMe timeouts and resets, file system checksum errors |

and the error counters the machine has: EDAC (ECC RAM) and amdgpu RAS (cards with ECC VRAM). On this machine
(2026-12-06) there are neither: the RAM has no EDAC controller and the RX 7900 XTX has no RAS counters, so a silent
bit flip in RAM or VRAM is not seen here. A journal that cannot be read shows `-`, not 0. It runs in the server's
Python process, nothing in the engine.

## Expert map (ALMOND_EXPERT_MAP)

Opt-in: with `ALMOND_EXPERT_MAP` set in a configuration's `env`, e.g.

```json
"env": {"ALMOND_EXPERT_MAP": "local/expert-map.json"}
```

the engine counts every routed expert by where it was served from, per layer and expert, and after each request (after
its DONE line) writes the counts and the experts its VRAM cache holds to that file
(`include/almond/core/expert_map.hpp`; written beside it and renamed). The server reads it into `/metrics` when it
changes; the monitor draws it under `e`: one row per layer, each cell a group of experts in the colour of the source
most of its routes came from, brighter the more it was routed to, the share served from a card's VRAM, and the experts
most routed to from off the cards.

| engine | sources | resident now | where it counts |
|---|---|---|---|
| hy4 (EXL3 cache) | VRAM, RAM | yes | `src/hy4/hy4_exl3.cu`, the card thread and the prompt path |
| GLM (fast path) | VRAM, RAM, disk, CPU | yes, each part's card | `src/glm/core/glm_fast_path.cu`, the service thread |
| Qwen3.8-Flash | VRAM, RAM, file | the main card's cache | `src/qwen/core/expert_source.cpp`, the hit paths and `blob` |
| DeepSeek | VRAM, the peer card, RAM over PCIe, file, CPU | the main card's cache | `src/ds41/ds41_moe.cpp`, the per-layer stats |
| Inkling 2 Mini (native) | VRAM (every expert is on card 0) | all | `k_route`, an atomic add per pick on the card |
| Qwen3.8-27B, SenseNova | dense: no experts | - | - |

Without the variable the engines do what they did: one check of a flag fixed at start (hy4, GLM, Qwen, DeepSeek), a
null pointer to the router kernel (Inkling). With it: a host-side increment per route where the source is already
decided (an atomic add on the card for Inkling) and a file of a few hundred KB after each answer.

Not measured yet: the decode speed with the map on against off, on any engine. Until it is, keep it off for
measurements. Not checked yet: the counts against a running engine (the code compiles; the monitor was tested on
made-up maps). Qwen counts its VRAM hits at the expert cache's hit paths and its RAM / file reads in `blob`; a path
that serves experts another way would not be counted.
