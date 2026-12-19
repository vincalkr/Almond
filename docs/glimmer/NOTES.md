# Muse Glimmer 1.5 (30B dense)

Measured on 2x AMD RX 7900 XTX (`gfx1100`, 24 GiB each, factory clocks/voltage; Card 0 PCIe 4.0 x16, Card 1 PCIe 4.0 x2), Ryzen 9 9900X, ROCm 10.2.

## Configurations

- **`local/glimmer-local.json`** (`./almond -m glimmer`, `./almond serve --model glimmer`):
  - `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (14.61 GiB) on Card 0 (`HIP_VISIBLE_DEVICES=0`), 256K `q8_0` KV, `--ubatch 1024 --batch 4096`.
  - Engine: `build-llama-rdna/almond-llama` (`src/llama_bridge/almond_llama.cpp` linked against `stew675/llama.cpp` `rdna-boosts` `a4a57ac`, built for `gfx1100` with HIP graphs, RDNA3 MMVQ/MMB/FA).
  - Speculative drafter: `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`--spec-type draft-dflash2 --draft-max 15`, 1.75 GiB).
  - Vision: `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (1.91 GiB) resident on GPU 0 via `build-llama-latest/almond-vision` (~61 ms per image).
- **`local/glimmer-q8-local.json`** (`./almond -m glimmer-q8`):
  - `Muse-Glimmer-1.5-30B-Q8_0.gguf` (27.58 GiB) across Cards 0 and 1 (`HIP_VISIBLE_DEVICES=0,1`), `--split layer --tensor-split 0.5,0.5`, 256K `q8_0` KV, `--ubatch 512 --batch 2048`.
  - Engine: `build-llama-latest/almond-llama` (upstream `llama.cpp` `b13501` `76559a2`), which overlaps 4 microbatches of 512 across both GPUs via 2-GPU pipeline parallelism (`1,818 tok/s` `pp2048` vs `1,278` on `rdna-boosts` layer split).
  - Speculative drafter: `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`--spec-type draft-dflash2 --draft-max 15`, 2.76 GiB).
  - Vision: `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` resident on GPU 0.

## Measured Performance & Zero-Loss Parity

### Reference PPL (1024 tokens of `docs/OPTIMIZATION_PLAYBOOK.md`, 511 scored, `q8_0` KV)

| Model | Engine | Split | PPL | Notes |
|---|---|---|---:|---|
| Q8_0 | `build-llama-latest` | `layer` | 8.9052 | Reference |
| Q8_0 | `build-llama-rdna` | `tensor` | 8.8914 | no loss (lower than the reference) |
| UD-Q4_K_XL | `build-llama-latest` | 1-GPU | 9.2345 | KL(Q8_0 \|\| Q4) = 0.04687, top-1 92.19% |
| UD-Q4_K_XL | `build-llama-rdna` | 1-GPU | 9.2218 | no loss (lower than the reference) |

### Raw Target Throughput (`llama-bench`, `q8_0` KV, FA=1, no drafter)

| Config | Engine | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) |
|---|---|---:|---:|---:|
| Q4 1-GPU (`ub=512`) | `build-llama-latest` | 1,096.6 | 1,086.4 | 43.17 |
| Q4 1-GPU (`ub=1024`) | `build-llama-rdna` | **1,133.6** | **1,161.1** (+6.9%) | **46.39** (+7.5%) |
| Q8 2-GPU `layer` (`ub=512`) | `build-llama-latest` | 1,149.9 | **1,818.2** | 24.87 |
| Q8 2-GPU `layer` (`ub=1024`) | `build-llama-rdna` | 1,178.5 | 1,278.4 | 24.55 |
| Q8 2-GPU `tensor` (`ub=1024`) | `build-llama-rdna` | 874.3 | 917.4 | **41.39** |

### End-to-End Server Throughput (`serve-ab.py`, `temp=0`, 300 tokens out, DFlash2 active, 256K ctx)

| Config | `short` pp / tg | `18k` (16,574 tok) pp / tg | `64k` (60,401 tok) pp / tg |
|---|---:|---:|---:|
| Q4 1-GPU (`build-llama-latest`, `ub=512`) | 636.0 / 79.7 | 1,005.0 / 63.6 | 894.7 / 47.4 |
| **Q4 1-GPU (`build-llama-rdna`, `ub=1024`)** | 390.7* / 56.6* | **1,059.1 / 124.0** | **963.4 / 57.9** (+22%) |
| **Q8 2-GPU `layer` (`build-llama-latest`, `ub=512`)** | **427.8 / 44.7** | **1,541.9 / 41.8** | **1,369.1 / 30.2** |
| Q8 2-GPU `layer` (`build-llama-rdna`, `ub=1024`) | 434.3 / 36.1 | 1,137.1 / 40.3 | 1,025.3 / 35.7 |
| Q8 2-GPU `tensor` (`build-llama-rdna`, `ub=1024`) | 391.2 / 33.8 | 790.3 / 37.1 | 756.1 / 48.3 |

\* First request includes cold HIP graph capture and session-dependent draft acceptance.

## Architecture Notes

- `52` dense layers (`d=6656`, `F=19968`, `32` Q / `2` KV heads, `head_dim=128`), SWA 2048 on `[T,T,T,F]` x 13, Global NoPE on `il%4==3`.
- Tokenizer pre-regex is `inkling2` (`tools/almond_tokenizer.py`), chat template emits `to=self` / `to=commentary` / `to=user` / `to=<tool>` + `<atem:function_calls>` (translated in `tools/glimmer/serve/serve_glimmer.py`).
- Vision uses `<|patch|>` (id `200092`) expanded to the SVE1 image token count from `almond-vision`.
- A prototype native HIP engine (`almond-glimmer-native`) was also evaluated (`38.3 tok/s` Q4 1-GPU, `39.3 tok/s` decode / `433 tok/s` prefill Q8 TP=2) and dropped because `build-llama-rdna` beat it across every metric while retaining full DFlash2 and vision support.
