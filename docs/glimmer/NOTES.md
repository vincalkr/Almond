# Muse Glimmer 1.5 (30B dense)

Native implementation inside Almond's single C++/HIP executable `build-hip-fused/almond-engine` (`--glimmer`, `src/glimmer/glimmer.cpp`, `src/glimmer/glimmer_vision.cpp`).

Measured on 2x AMD RX 7900 XTX (`gfx1100`, 24 GiB each, factory clocks/voltage; Card 0 PCIe 4.0 x16, Card 1 PCIe 4.0 x2), Ryzen 9 9900X, ROCm 10.2.

## Configurations

- **`local/glimmer-local.json`** (`./almond -m glimmer`, `./almond serve --model glimmer`):
  - `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (14.61 GiB) on Card 0 (`HIP_VISIBLE_DEVICES=0`), 256K `q8_0` KV (`1.89 GiB`), `--ubatch 2048`.
  - Engine: `build-hip-fused/almond-engine --glimmer` (52-layer hybrid SWA-2048 + Global NoPE on Almond's vendored `ggml-hip`).
  - Speculative drafter: native DFlash2 (`--dflash models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --dflash-n 15`, 1.75 GiB, `GGML_ROPE_TYPE_NEOX`).
  - Vision: native 50-layer Muse Glimmer ViT (`--mmproj models/muse-glimmer-1.5/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, 1.91 GiB) running in-process on GPU via `MMI1` protocol (`tools/glimmer/serve/serve_glimmer.py`).
- **`local/glimmer-q8-local.json`** (`./almond -m glimmer-q8`):
  - `Muse-Glimmer-1.5-30B-Q8_0.gguf` (27.58 GiB) across Cards 0 and 1 (`HIP_VISIBLE_DEVICES=0,1`), 2-GPU layer split (`--split 26`, optional `--tp`), 256K `q8_0` KV, `--ubatch 1024`.
  - Speculative drafter: native DFlash2 (`dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`, `--dflash-n 15`, 2.76 GiB).
  - Vision: native in-process GPU ViT (`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`).

## Measured Performance & Zero-Loss Quality

### PPL (1,024 tokens of `docs/OPTIMIZATION_PLAYBOOK.md`, BOS=200000, 511 scored tokens)

| Model | Mode | KV | PPL | Notes |
|---|---|---|---:|---|
| Q8_0 | 2-GPU `--tp` | `q8_0` | **8.9010** | Zero loss (bit-exact greedy parity vs layer split) |
| Q8_0 | 2-GPU layer split | `q8_0` | **8.9098** | Reference Q8_0: 8.9052 |
| UD-Q4_K_XL | 1-GPU | `f16` | **9.2532** | — |
| UD-Q4_K_XL | 1-GPU | `q8_0` | **9.2544** | Zero loss vs `f16` KV; bit-exact greedy parity with DFlash2 |

### Direct `--bench 128` (1,024-token prompt, DFlash2 active, `q8_0` KV)

| Config | Prefill (tok/s) | Decode (tok/s) | DFlash2 drafts accepted |
|---|---:|---:|---:|
| Q4 1-GPU | **1,119** | **58.9** | 88 / 585 |
| Q8 2-GPU layer split | **1,101** | **60.8** | 98 / 435 |
| Q8 2-GPU `--tp` | 752 | **68.4** | 98 / 435 |

### End-to-End Server Throughput (`serve_glimmer.py`, `temp=0`, 256K ctx, DFlash2 + in-process GPU Vision)

| Config | Vision (146 tok) | `short` tg | `18k` pp / tg | `64k` pp / tg |
|---|---:|---:|---:|---:|
| **`glimmer` (Q4 1-GPU)** | `"A yellow square is centered on a blue background."` (**134.5 tok/s**) | **66.2 tok/s** | **983.4 / 60.3** | **823.9 / 50.1** |
| **`glimmer-q8` (Q8 2-GPU)** | `"A yellow square is centered on a blue background."` (**116.3 tok/s**) | **47.6 tok/s** | **962.5 / 47.7** | **798.5 / 50.3** |

### Q4 `--ubatch` Sweep (`--bench 64`, `16,384`-tok prompt, `256K` `q8_0` KV, DFlash2 `--dflash-n 15`)

| Config | Prompt (ms / tok/s) | Decode (tok/s) | Notes |
|---|---:|---:|---|
| `--ubatch 1024` | `17,174.5 ms` / `954.0` | `15.86` | `32/32` greedy parity with `2048` |
| **`--ubatch 2048`** | **`15,987.1 ms` / `1,024.8`** | **`15.95`** | **`+7.4%` pp**; with `--mmproj`: **`16,084.0 ms` (`1,018.7 tok/s`)**, zero OOM |

## Architecture Notes

- `52` dense layers (`d=6656`, `F=19968`, `32` Q / `2` KV heads, `head_dim=128`), weightless `embd_norm` after image embedding substitution, SWA 2048 (`GGML_ROPE_TYPE_NORMAL`) on `[T,T,T,F]` x 13, Global NoPE on `il%4==3`, attention output sigmoid gate (`attn_gate`), `post_attn_norm` / `post_ffn_norm` (`eps=1e-8`), `logit_scale=0.196116`, `softcap=20.0`.
- Conversations on disk (`conversation_dir` in the configuration, `local/glimmer-slots` / `local/glimmer-q8-slots`, 16 GiB): the wrapper saves the engine's KV state (`SAVE`/`RESTORE`, `src/glimmer/glimmer.cpp`) after each reply and restores the longest matching one when the engine no longer holds it (a restart, a model switch on the router). Without it the engine's only reuse was its single in-RAM prefix cache (`prompt()`), so every restore re-read the prompt from token 0.
- DFlash2 drafter runs with `GGML_ROPE_TYPE_NEOX` and verifies greedily with 100% bit-exact parity against target-only decode.
- Tokenizer pre-regex is `inkling2` (`tools/almond_tokenizer.py`), chat template emits `to=self` / `to=commentary` / `to=user` / `to=<tool>` + `<atem:function_calls>` (translated in `tools/glimmer/serve/serve_glimmer.py`).
- Vision uses `<|patch|>` (id `200092`) packed via `MMI1` (`w, h, RGB` resized to multiples of 28) and encoded directly in-process by `src/glimmer/glimmer_vision.cpp`.
