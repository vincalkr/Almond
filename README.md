<p align="center"><img src="tools/gui/assets/almond.svg" alt="Almond" width="96" height="96"></p>

<h1 align="center">Almond - MoE and dense models on RX 7900 XTX</h1>

<p align="center"><b>DeepSeek-V4.1-Flash-1214, GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Hy4-flash, Mistral 5 Nano and Muse Glimmer 1.5 on one or two RX 7900 XTX, their experts across VRAM, pinned RAM and NVMe; the dense Qwen3.8-27B on one card</b><br>
Linux - ROCm/HIP - MIT - [<!-- version -->v0.3.0<!-- /version -->](CHANGELOG.md)</p>

A C++/HIP inference engine for large MoE models and dense ones, an OpenAI- and Anthropic-compatible server, a router
that serves every model at one address, and a terminal chat with an agent mode (also on Telegram). One executable,
`build-hip-fused/almond-engine`, runs DeepSeek, GLM, the Qwen models, Hy4, Muse Glimmer 1.5 and Mistral 5 Nano.

## Models

| model | files | `-m` | cards | context |
| --- | --- | --- | --- | --- |
| DeepSeek-V4.1-Flash-1214 | [Unsloth's UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF), 300.5 GB with its Engram table (165 GB without) | `deepseek` (default of `./almond serve`) | 2 (or 1: `--gpu 0`) | 256K |
| GLM-5.3-Flash | GSQ-RCO 3.5bit, 137 GB, with its MTP block | `glm` (default of `./almond`) | 2 | 256K |
| Qwen3.8-Flash-Next | [Unsloth's UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF), 111 GB, MTP | `qwen`, `qwen-1m` | 2 | 256K / 1M |
| Qwen4-35B-A3B | Unsloth's Q8_0, 60 GB, MTP | `qwen4` | 1 | 256K |
| Qwen3.8-27B (dense) | [ISTA-DASLab's GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) 11.3 GiB, or [Unsloth's Q8_0](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | `qwen27`, `qwen27-q8` | 1 / 2 | 192K / 256K |
| Hy4-flash | [0xBakeer's EXL3 3.0 bpw](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-EXL3-3.0), 103 GB, MTP + DFly2 drafter | `hy4`, `hy4-256k` | 2 | 128K / 256K |
| Muse Glimmer 1.5 (dense 30B) | [Unsloth's UD-Q4_K_XL](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) 14.6 GiB, or Q8_0 27.6 GiB, DFlash2 + vision | `glimmer`, `glimmer-q8` | 1 / 2 | 256K |
| Mistral 5 Nano (95B-A7B) | [Unsloth's UD-Q4_K_XL](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) (MXFP4 MoE + Q8_0 dense) 49.7 GiB, MTP + vision | `mistral` | 2 | 256K |

Every model reads images when its encoder is downloaded (the profile switches to its `-vision` configuration by
itself). The configurations are in `local/` (`local/router.json` lists them); `./almond models` shows what is
downloaded. How each model is set up and measured: [docs/MODELS.md](docs/MODELS.md).

## Performance

Two RX 7900 XTX (card 1 behind the chipset, an effective PCIe x2), Ryzen 9 9900X, 122 GiB RAM, PCIe 5.0 NVMe, cards at
factory clocks.

| model | decode | prompt | measured |
| --- | ---: | ---: | --- |
| DeepSeek-V4.1-Flash-1214 | 15-17.5 tok/s | 516-616 tok/s at 18K, 813 at 64K | server, 2026-12-18 ([V41_EXACT_FAST](docs/ds4/V41_EXACT_FAST.md)) |
| GLM-5.3-Flash | 33.8 tok/s | 492-510 tok/s at 18.9K | server, 2026-11-02 / 2026-11-28 ([MODELS](docs/MODELS.md)) |
| Qwen3.8-Flash-Next | 73.5 tok/s | 20K tokens in 23-25 s | server, 2026-11-28 ([MODELS](docs/MODELS.md)) |
| Qwen4-35B-A3B Q8_0 | 67.3 tok/s with MTP | | server, 2026-12-14 ([MODELS](docs/MODELS.md)) |
| Qwen3.8-27B IQ3_S | 73.3 tok/s with MTP | | one-shot greedy, 2026-11-07 ([MODELS](docs/MODELS.md)) |
| Hy4-flash (128K) | code 32.2, prose 21.8 tok/s | 505-564 tok/s at 8.5K | server, 2026-12-05 ([EXL3](docs/hy4/EXL3.md)) |
| Muse Glimmer 1.5 Q4 / Q8 | 50.1-66.2 / 47.6-50.3 tok/s | 824-983 / 799-963 tok/s at 18K-64K | server + DFlash2, 2026-12-19 ([glimmer](docs/glimmer/NOTES.md)) |
| Mistral 5 Nano (UD-Q4_K_XL) | 46.5-57.2 tok/s with MTP | 568.4 tok/s at 9K, 632.2 on 1K bench | server + MTP, 2026-12-20 ([mistral](docs/mistral/NOTES.md)) |

Quality: DeepSeek-1214 on Lucebox's held-out set ppl 9.54, KL 0.158 and top-1 83.0% against the 1214 checkpoint
(ppl 8.73); GLM PPL 13.51 over 4,080 tokens; Qwen3.8-27B PPL 6.1552 against llama.cpp's 6.1542 on the same text;
Hy4's EXL3 pack KL 0.328 from a Q8_0 reference; Muse Glimmer 1.5 PPL 9.2544 (Q4) / 8.9010 (Q8_0); Mistral 5 Nano
PPL 9.6294 (`q8_0` KV) over 511 tokens (7.0325 over 4,088 tokens).

## Requirements

| | |
| --- | --- |
| OS, GPU stack | Linux, ROCm (10.2 here) with `hipcc`, hipBLAS, hipBLASLt and `/opt/rocm/lib/llvm/bin/clang++` |
| GPU | RX 7900 XT / XTX (`gfx1100`); a second 24 GB card is used as an expert tier when present |
| RAM | 128 GB class (DeepSeek's engine holds ~94 GB with its 80 GiB arena) |
| CPU | x86-64 with AVX2 (AVX-512 used when present) |
| disk | an NVMe for `models/`: DeepSeek ~301 GB, GLM ~142 GB, Qwen3.8-Flash ~113 GB, Qwen4 ~60 GB, Qwen3.8-27B 13 or 29 GB, Hy4 ~113 GB, Glimmer 19 or 33 GB, Mistral 5 Nano ~61 GB |
| tools | `cmake` >= 3.24, gcc, Python 3, curl, `aria2c` |

## Quick start

```sh
./setup.sh                 # tools, .venv, the models to download, the build, power-tune
./almond -m glm            # the chat (it starts the router on 127.0.0.1:8150); ./almond alone: the help
```

or by hand:

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
local/fetch.sh             # lists the models and their state, asks which to download (--list only lists)
./build.sh                 # ggml, the engines, the image encoders (tens of minutes the first time)
./almond serve             # one model's server (--model glm, qwen, ...); --router: all of them at one address
```

- `local/fetch.sh` marks what does not fit this machine and picks the quantization: each one is a separate item with
  its own configuration and router name (`qwen27` IQ3_S, `qwen27-q8` Q8_0).
- The API is at `http://127.0.0.1:8150/v1` (OpenAI and Anthropic). Never expose a server beyond `127.0.0.1` without
  `--api-key`. `./stop.sh` stops it.
- `./almond serve --gpu 0` runs on one card; `--config FILE` a given configuration.

## The chat and the rest

```sh
./almond -m glm                              # a conversation; /help lists the commands
./almond-gui                                 # native desktop GUI (./tools/gui/install.sh adds launcher; docs/GUI.md)
./almond -m glm -p "..."                     # one prompt, the answer on stdout
./almond -m deepseek --agent --tools all     # the agent: files, commands, web, grep, git, subagents...
./almond --planner glm --executor qwen4      # orchestrator: plan with a large model, execute with a fast one (/orch)
./almond -m qwen27 --gui-use                # the agent sees the screen, drives the mouse and keyboard (/gui)
./almond -c [NAME]                           # resume a saved conversation (-m another model)
./almond telegram                            # the same chat on a Telegram bot
./almond --monitor                           # the running server's state
```

All the details in [docs/CHAT.md](docs/CHAT.md): the router and the server's APIs (tokenize, completions, batches),
the chat's commands, thinking levels and sampling per model, the agent and its tools, the sequential
planner/executor orchestrator ([docs/ORCHESTRATOR.md](docs/ORCHESTRATOR.md)), MCP, document search,
compaction, Telegram, images, speech to text, text to speech, embeddings and the conversation caches.

Other tools: `./almond-bench` quality benchmarks ([docs/BENCH.md](docs/BENCH.md)), `./almond-quant` quantization
recipes ([docs/QUANT.md](docs/QUANT.md)), `./almond-fetch URL` Hugging Face GGUF downloads
([docs/FETCH.md](docs/FETCH.md)), `build-gpu/gpu_stress` card stability test ([docs/GPU_STRESS.md](docs/GPU_STRESS.md)),
`tools/disk/model_read_check.py` model file read speed ([docs/DISK.md](docs/DISK.md)).

## DeepSeek on another machine

- **Power-tune** (optional, root): decode reads an expert from the NVMe every 10-20 ms, and between reads the drive
  and the CPU cores fall asleep. `sudo local/install-power-tune.sh` once, and `./almond serve` keeps them awake while
  it runs (also RAM bandwidth 51-54 -> 61-62 GB/s); `DS41_POWER_TUNE=0` leaves the settings alone.
- **The configuration**: `local/cfg.py` edits `local/ds41-local.json` (`python3 local/cfg.py show`):

  ```sh
  python3 local/cfg.py arg --threads 8         # the CPU's physical cores (12 here)
  python3 local/cfg.py arg --arena-gib 50      # pinned RAM for experts: 80 GiB on 122 GiB here, keep ~40 GiB free
  ```

  The arena is the biggest lever after the cards: an expert in neither VRAM nor the arena is read from the NVMe.
  `--vram-margin` (0.5 GiB) is the VRAM left free beside the expert cache.
- **Expert rank**: which experts live in VRAM and in the arena follows `local/rank-1214.bin`. The server counts what the
  model routes (`local/routes-1214`); `local/update-rank.sh` builds a new rank from those counts, measures it against
  the one in use (~30 minutes, the server stopped) and applies it only if faster.

## Versioning & Git Flow

The single version source of truth is [VERSION](VERSION) (SemVer `X.Y.Z`), with release notes in
[CHANGELOG.md](CHANGELOG.md). Both `./almond --version` and `./almond-gui --version` print it, the desktop GUI shows
it next to the logo, and the server/router expose it on `/health` and `/metrics`.

Branches follow Git Flow (`main`, `develop`, `feature/*`, `release/*`, `hotfix/*`, and `v*` tags).
Use `./tools/release.py` (or `./almond release`):

```sh
./almond release show              # current version, branch, latest tag, next bumps
./almond release minor             # start + finish + local tag vX.Y.Z (never pushes; also patch/major/X.Y.Z)
./almond release bump patch        # update VERSION, CHANGELOG.md, and README.md only
./almond release start minor       # git flow release start X.Y.Z + bump + commit
./almond release finish            # git flow release finish + local tag vX.Y.Z (never pushes)
```

## Development

- `./build.sh`; server tests (no GPU or model): `.venv/bin/python -m unittest discover -s serve -p "test_*.py" -t .`
  (in parallel: see AGENTS.md).
- Measurements: `local/bench-v41/`, quality `local/eval-lucebox/`.
- [HANDOVER.md](HANDOVER.md) - the state and what is open; [docs/MODELS.md](docs/MODELS.md) - each model;
  [docs/ds4/V41_EXACT_FAST.md](docs/ds4/V41_EXACT_FAST.md) - DeepSeek and every measurement behind it;
  [docs/ds4/AMD_HIP_NOTES.md](docs/ds4/AMD_HIP_NOTES.md) - the HIP port; [docs/SPEED_LEVERS.md](docs/SPEED_LEVERS.md) -
  the speed levers tried; [docs/HIPBLASLT_TUNING.md](docs/HIPBLASLT_TUNING.md);
  [docs/ENGINES_WATCH.md](docs/ENGINES_WATCH.md) - other engines; `docs/hy4/`, `docs/glimmer/`, `docs/mistral/`, `docs/qwen4/`;
  [docs/ASSISTANT.md](docs/ASSISTANT.md) - document search, notes, voice, notifications.
