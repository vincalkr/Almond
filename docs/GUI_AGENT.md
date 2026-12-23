# Fast GUI Sub-Agent (`gui_do` / `gui_locate`)

With `--gui-use` (or `/gui on`), the main model (orchestrator) can delegate visual desktop interaction to a
specialized vision-language model served on demand by `build-llama-latest/build/bin/llama-server`
(`tools/cli/gui_agent.py`):
- **`MAI-UI-8B.Q4_K_M` + `mmproj-Q8_0`** (`5.78 GB`) on **GPU 1** when free (`glimmer`, `qwen27`, `qwen4` 256K).
- **`MAI-UI-2B.Q4_K_M` + `mmproj-Q8_0`** (`1.53 GB`) on **CPU** (12 physical cores) when both GPUs are occupied
  (`qwen4-1m`, `glm`, `ds41`, `mistral-*`, `hy4`), or as a fallback when the 8B file is not downloaded.

When the router (`tools/router/almond_router.py`) loads a new main model, it automatically releases any idle
`llama-server` holding a GPU (`~/.local/state/almond/gui-agent.json`, verifying `/proc/<pid>/cmdline`); the next
`gui_click(target=...)` / `gui_locate` / `gui_do` call transparently restarts on CPU (2B) or GPU 1 (8B).

Why: sending every intermediate screenshot through a 30B–422B orchestrator is slow and fills its context window with
image tokens (e.g. 41 screenshots reaching 143K tokens).  The sub-agent runs a compact sliding-window loop outside the
main conversation (~1K tokens per step: short system prompt, task, last 5 actions, latest screenshot) and returns only
a brief summary plus one final screenshot.

Tool priority given to the orchestrator (`AGENT_GUI_PROMPT` in `tools/cli/almond_cli.py`):
1. AT-SPI accessibility tools (`gui_windows`, `gui_focus`, `gui_find`, `gui_read`, `gui_act`): exact text, zero pixels.
2. Specialized GUI sub-agent: `gui_click(target="...", zoom=true)` to locate and click in one fast turn (saves a full
   orchestrator round-trip), `gui_locate(target, zoom=true)` for coordinates only, and `gui_do(task)` only for simple,
   atomic 1–3 step actions.
3. Manual portal tools (`gui_screenshot`, `gui_click`, `gui_drag`, `gui_type`, `gui_key`, `gui_scroll`, `gui_wait`).

## Installation (reproducible)

```bash
./local/fetch.sh gui-agent    # downloads MAI-UI-8B (GPU 1, 5.8 GB) + MAI-UI-2B (CPU, 1.5 GB) and writes local/gui-agent.json
./build.sh                    # builds build-llama-latest/build/bin/llama-server automatically when models/gui-agent exists
./setup.sh --check            # verifies llama-server and models
```

If `llama-server` is missing on an existing build without re-downloading models: `LLAMA_TOOLS=1 ./build.sh`.

## Configuration (`local/gui-agent.json`)

```json
{
  "model": "models/gui-agent/MAI-UI-8B.Q4_K_M.gguf",
  "mmproj": "models/gui-agent/MAI-UI-8B.mmproj-Q8_0.gguf",
  "cpu_model": "models/gui-agent/MAI-UI-2B.Q4_K_M.gguf",
  "cpu_mmproj": "models/gui-agent/MAI-UI-2B.mmproj-Q8_0.gguf",
  "device": "auto",
  "gpu_index": 1,
  "min_vram_mb": 7168,
  "max_px": 1280,
  "cpu_max_px": 1280,
  "threads": 0,
  "port": 8155,
  "idle_s": 300,
  "max_steps": 15,
  "zoom_on_retry": true,
  "think": false
}
```

- `device`: `"auto"` (default) picks the discrete GPU at `gpu_index` (default `1`, `ROCm1`) when it has at least
  `min_vram_mb` free (so 1-GPU main models like Glimmer Q4, Qwen3.8-27B and Qwen4-35B leave GPU 1 free for zero-swap
  execution), otherwise another free discrete GPU, otherwise CPU (`-ngl 0 --no-mmproj-offload --device none`).
  Explicit values: `"gpu0"`, `"gpu1"`, `"cpu"`.  No hot-swap of the main model is performed.
- `threads`: `0` auto-detects physical CPU cores (capped at 12) to avoid SMT contention.
- `idle_s`: seconds of inactivity before stopping the child `llama-server` (`0` keeps it alive until CLI exit or
  `/gui off`).
- `max_px` / `cpu_max_px`: longest screenshot side sent to the model on GPU / CPU.  Setting `cpu_max_px` to `960`
  cuts CPU cold latency from `4.14 s` to `2.26 s` at the cost of lower accuracy on tiny icons (`4/5` vs `5/5`).
- `think`: `false` uses compact output (`<answer>` / `<tool_call>`); `true` enables `<grounding_think>` / `<thinking>`.
- Logs: `~/.local/state/almond/gui-agent.log` (never piped in memory).
- Environment overrides: `ALMOND_GUI_AGENT_DEVICE`, `ALMOND_GUI_AGENT_MODEL`, `ALMOND_GUI_AGENT_MMPROJ`,
  `ALMOND_GUI_AGENT_MAX_PX`, `ALMOND_GUI_AGENT_CPU_MAX_PX`, `ALMOND_GUI_AGENT_THREADS`, `ALMOND_GUI_AGENT_PORT`,
  `ALMOND_GUI_AGENT_IDLE_S`.

## Measured Benchmarks (2026-12-23)

Measured on a real `2000x1125` GNOME desktop screenshot (`uploaded_media_1798010750730.png`) with 5 targets (Firefox
dock icon, VS Code dock icon, terminal close `×`, middle tab close `×`, top bar clock text).  Hardware: **AMD Ryzen 9
9900X** (12C/24T Zen 5 AVX-512), **122 GiB RAM**, **RX 7900 XTX** (`ROCm1`).  `llama-server` flags:
`-c 4096 -b 2048 -ub 2048 --flash-attn on -ctk q8_0 -ctv q8_0 --no-webui -np 1`.  Hit threshold: `<= 40 px` on the
original `2000x1125` image.

### Model comparison (`1280x720`, fast prompt)

| Model | Device | Load | Cold step | Warm step (cached img) | Gen speed | Hits ≤40 px | Avg error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MAI-UI-2B.Q4_K_M`** | **GPU 1** | 1.22 s | **542 ms** (444 ms pp + 78 ms gen) | **94 ms** | 233.6 t/s | **5/5** | **9.9 px** |
| `MAI-UI-2B.Q8_0` | GPU 1 | 1.43 s | 484 ms (385 ms pp + 86 ms gen) | 100 ms | 210.3 t/s | 5/5 | 11.6 px |
| `Holo-3.1-0.8B.Q8_0` | GPU 1 | 1.01 s | 318 ms | 172 ms | 261.5 t/s | 3/5 | 7.1 px* |
| `Holo-3.1-4B.Q4_K_M` | GPU 1 | 1.89 s | 609 ms | 446 ms | 153.2 t/s | 4/5 | 17.7 px |
| **`MAI-UI-2B.Q4_K_M`** | **CPU (t=8)** | 0.80 s | **5,154 ms** (4,678 ms pp + 463 ms gen) | **522 ms** | 39.0 t/s | **5/5** | **10.6 px** |
| `MAI-UI-2B.Q8_0` | CPU (t=8) | 0.60 s | 6,105 ms (5,387 ms pp + 705 ms gen) | 757 ms | 26.0 t/s | 5/5 | 11.4 px |
| `Holo-3.1-0.8B.Q8_0` | CPU (t=8) | 0.60 s | 2,325 ms | 2,179 ms | 57.2 t/s | 2/5 | 14.0 px* |
| `Holo-3.1-4B.Q4_K_M` | CPU (t=8) | 1.26 s | 7,348 ms | 6,923 ms | 18.0 t/s | 4/5 | 14.6 px |

*`Holo-3.1` (Qwen 3.5 hybrid) re-evaluated all ~904 prompt tokens on every reused-image query instead of hitting the
prefix cache (`MAI-UI-2B`, Qwen3-VL standard attention, reused it in `11 ms` on GPU 1 / `68 ms` on CPU), and
`Holo-3.1-0.8B` dropped the closing `]` bracket on 2–3/5 raw JSON replies.

### `MAI-UI-2B.Q4_K_M` resolution and prompt sweep

| Device | Threads | Size | Prompt tokens | Cold step | Hits ≤40 px | Avg error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GPU 1 | 8 | `960x540` | 581 | 392 ms | 4/5 | 20.0 px |
| GPU 1 | 8 | **`1280x720`** | 951 | **504 ms** | **5/5** | **9.9 px** |
| GPU 1 | 8 | `1600x900` | 1,471 | 679 ms | 5/5 | 7.6 px |
| GPU 1 | 8 | `1280x720` (`think=true`) | 1,039 | 611 ms | 5/5 | 7.9 px |
| CPU | 12 | `768x432` | 407 | 1,634 ms | 1/5 | 447.7 px |
| CPU | 12 | `960x540` | 581 | 2,360 ms | 4/5 | 24.2 px |
| CPU | 12 | **`1280x720`** | 951 | **4,140 ms** | **5/5** | **10.6 px** |

### `MAI-UI-2B.Q4_K_M` CPU thread sweep (`960x540`, Ryzen 9 9900X)

| Threads | Cold step | Vision + prompt | Gen (19 tok) |
| :---: | :---: | :---: | :---: |
| 4 | 4,702 ms | 4,202 ms | 490 ms (38.1 t/s) |
| 6 | 3,462 ms | 3,012 ms | 441 ms (42.9 t/s) |
| 8 | 2,792 ms | 2,350 ms | 432 ms (43.1 t/s) |
| **12** (physical cores) | **2,258 ms** | **1,859 ms** | **390 ms (42.2 t/s)** |
| 16 (SMT) | 2,426 ms | 2,010 ms | 408 ms (43.2 t/s) |

### Performance optimizations (measured 2026-12-23, `MAI-UI-2B.Q4_K_M` on GPU 1)

- **Background prewarm (`prewarm_async`):** `/gui on` and `--gui-use` start `llama-server` on GPU 1 and run a 1-token
  warmup in the background, cutting the first call from `491.9 ms` (`+1.2 s` cold load) to **`323.9 ms`** warm.
- **Direct fast JPEG + `BILINEAR` in `gui_portal.py`:** replaces `PNG (optimize=True)` + decode + `JPEG (optimize=True)`
  (`47.25 ms` roundtrip on top of PNG encode, `534 KiB`) with direct `BILINEAR` (`8.29 ms`) + `JPEG q=85 opt=False`
  (`1.34 ms`, `167 KiB`) = **`9.6 ms` total**; `gui_agent.locate()` skips re-encoding when given a JPEG URL.
- **Native full-res `crop` op in `gui_portal.py`:** zoom crops straight from the cached full-resolution PipeWire frame
  instead of zooming a downscaled `1280x720` thumbnail:
  - `frac=0.40` (`800x450`): **`185.3 ms`**, **`7.5 px`** error *(default)*.
  - `frac=0.30` (`600x337`): `138.1 ms`, `11.2 px` error.
  - `frac=0.25` (`500x281`): `120.5 ms`, `32.7 px` error (too tight).
- **Stop strings:** `stop=["}"]` in fast grounding cuts generation from `18 tok / 73.0 ms` to **`14 tok / 55.7 ms`**;
  `stop=["</tool_call>"]` in `gui_do`.
- **Single-turn `gui_click(target="...", zoom=true)`:** locates and clicks inside Python without returning coordinates
  to the orchestrator first, removing an entire 2–4 s LLM turn per visual click.
- **Adaptive settle (`_gui_after`):** polls after `0.15 s` and returns once the screen updated (`+0.10 s` = `0.25 s`
  instead of always sleeping `0.60 s`), while still waiting up to `GUI_SETTLE` if the UI has not changed yet.

### Strict 12-target precision benchmark (GPU 1, `2000x1125`, exact pixel centers)

Includes tight adjacent window buttons (`–`, `□`, `×`, 36 px apart), 7 adjacent dock icons (~26 px wide), the middle
tab `×` and top-bar clock text.  Without zoom, all models miss adjacent icons; native-res zoom (`frac=0.40`) is on
by default for both `gui_locate` and `gui_click(target=...)`.

| Model | Mode | ≤12 px (dead-center) | ≤18 px (inside target) | Median error | Avg latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`MAI-UI-8B.Q4_K_M`** | **`fast + native zoom`** | **11/12** | **11/12** | **4.2 px** | **1,138 ms** |
| `Holo2-8B.Q4_K_M` | official + native zoom* | 9/12 | 10/12 | 4.9 px | 1,205 ms |
| `MAI-UI-2B.Q4_K_M` | `fast + native zoom` | 9/12 | 11/12 | 5.2 px | 555 ms |
| `Holo2-8B.Q4_K_M` | official (no zoom)* | 7/12 | 7/12 | 8.3 px | 705 ms |
| `MAI-UI-2B.Q4_K_M` | think (no zoom) | 6/12 | 9/12 | 13.2 px | 209 ms |
| `MAI-UI-2B.Q4_K_M` | fast (no zoom) | 5/12 | 9/12 | 12.8 px | 77 ms |
| `MAI-UI-8B.Q4_K_M` | fast (no zoom) | 5/12 | 7/12 | 17.2 px | 148 ms |
| `MAI-UI-8B.Q4_K_M` | think (no zoom) | 5/12 | 5/12 | 22.1 px | 672 ms |

*`Holo2-8B` uses its official `ClickCoordinates` JSON schema with `<think>\n</think>\n` assistant prefill (`enable_thinking:
false` alone left the answer inside `reasoning_content`).  `MAI-UI-8B.Q4_K_M` won cleanly on strict `<= 12 px`
accuracy (`11/12`, `4.2 px` median) while sharing the exact `MAI-UI` format and prefix cache with `MAI-UI-2B`.

### Unit tests

- `.venv/bin/python -m unittest discover -s tools/cli -p "test_gui_*.py"` (27 tests, no GPU needed).
