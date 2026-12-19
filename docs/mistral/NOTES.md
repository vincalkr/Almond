# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)

Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya (`LicenseRef-Maya-Attribution-1.0`).

Measured on 2x AMD RX 7900 XTX (`gfx1100`, 24 GiB each, factory clocks/voltage; Card 0 PCIe 4.0 x16 ~25 GB/s, Card 1 behind chipset PCIe 4.0 x2 ~3.0 GB/s), Ryzen 9 9900X (12c/24t AVX-512 VNNI), 122.5 GiB RAM, ROCm 10.2.

## Configuration (`local/mistral-nano-local.json`)

- **Model**: Unsloth `NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL` (2 shards, 54.04 GiB: native MXFP4 routed experts `44.62 GiB` + BF16 dense `9.22 GiB` + F32 norms `0.17 GiB`) in `models/mistral-5-nano/`.
- **MTP drafter**: `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (3.29 GiB), `--drafting auto` (MTP + lookup).
- **Vision**: `mmproj-BF16.gguf` (3.14 GiB) run inside `maya-nemochonk` on CPU (`--vision-cpu`, zero VRAM cost) via native `MMI1` protocol in `tools/mistral/serve/serve_mistral.py`, with `tools/mistral/maya_mmproj_pixtral.patch` mapping llama.cpp's `v.*` / `mm.*` Pixtral tensor names.
- **Engine**: `build-maya-nc/build/maya-nemochonk` (Project Maya standalone HIP build for `gfx1100`, built by `./build.sh`).
- **Context & KV**: `--ctx 262144 --kv q8 --kv-streaming off` (full 256K `q8` KV cache is only `1.49 GiB` total; keeping `--kv-streaming off` avoids the >32K PCIe x2 streaming cliff).
- **Asymmetric GPU placement**: `--layer-split 24,16 --reserve-gb 0.5 --cpu-threads 12`
  - Card 1 (PCIe 4.0 x2): 16 layers (`20.1 GiB`) + MTP -> **100% static in VRAM, zero PCIe x2 expert transfers**.
  - Card 0 (PCIe 4.0 x16): 24 layers (`34.1 GiB`) -> **9,679 experts resident in VRAM** across both cards + **4,657 experts in RAM** computed on 12-thread Zen 5 AVX-512 VNNI (`0` SSD reads).
  - Ready in `~9.5 s`.

## Zero-Loss Quality Parity

Evaluated on 1,024 tokens of `docs/OPTIMIZATION_PLAYBOOK.md` (511 scored tokens; 256 full 262,144-vocab logit rows compared against upstream `llama.cpp` `b13501` F16 KV):

| Engine | KV | PPL | KL vs `llama.cpp` F16 | Top-1 agreement |
|---|---|---:|---:|---:|
| `build-llama-latest` (`b13501`) | F16 | 9.7202 | reference | reference |
| `build-llama-latest` (`b13501`) | Q8_0 | 9.7311 | — | — |
| `build-llama-rdna` (ported `nemochonk`) | Q8_0 | 9.6933 | — | — |
| `maya-nemochonk` (`24,16`) | F16 | 9.7279 | 0.002178 | 96.09% |
| **`maya-nemochonk` (`24,16`)** | **Q8** | **9.6915** | **0.002177** | **96.48%** |

`maya-nemochonk` F16 KV vs Q8 KV on the same 256 rows: `KL = 0.001427`, top-1 agreement `99.22%`.

## End-to-End Server ABBA Benchmark (`serve-ab.py`, `temp=0`, 300 tokens out, 256K ctx)

Alternated 2-round ABBA (`B1, A1, A2, B2`) comparing Stage 1 `build-llama-latest` (`10` CPU MoE layers + `2 GiB` MoE cache + MTP) against `local/mistral-nano-local.json` (`maya-nemochonk`, `--layer-split 24,16 --reserve-gb 0.5 --kv q8 --kv-streaming off --mmproj --vision-cpu --drafting auto`):

| Prompt | `A1` (`llama.cpp`) pp / tg | `A2` (`llama.cpp`) pp / tg | `B1` (`maya-nemochonk`) pp / tg | `B2` (`maya-nemochonk`) pp / tg | Mean Gain (`B` vs `A`) |
|---|---:|---:|---:|---:|---:|
| `short` (126 tok) | 94.0 / 44.5 | 95.9 / 44.6 | 374.8 / 88.2 | 309.7 / 86.0 | **3.60x pp, +95.3% tg** |
| `18k` (16.6K tok) | 437.8 / 54.4 | 441.2 / 54.0 | 672.5 / 71.5 | 672.0 / 72.6 | **+53.0% pp, +33.0% tg** |
| `64k` (60.8K tok) | 415.1 / 50.9 | 415.2 / 50.6 | 557.0 / 70.7 | 557.5 / 68.7 | **+34.2% pp, +37.2% tg** |

### Placement Sweep Notes (`maya-nemochonk`, `--kv q8 --kv-streaming off`)

| Split / Threads | `short` pp / tg | `18k` pp / tg | `64k` pp / tg | Notes |
|---|---:|---:|---:|---|
| `auto` (`18,22`, 12T) | 311.1 / 72.5 | 790.4 / 61.2 | 648.6 / 58.2 | GPU1 (`29.1 GiB`) spills over PCIe x2 |
| `25,15` (12T) | 316.9 / 86.5 | 770.1 / 68.3 | 627.6 / 69.2 | GPU1 (`18.4 GiB`) 100% static |
| **`24,16` (12T)** | **327.8 / 84.7** | **782.7 / 71.8** | **634.9 / 69.8** | **GPU1 (`20.1 GiB + MTP`) 100% static; optimal** |
| `23,17` (`r0.5`, 12T) | 292.7 / 86.5 | 688.4 / 72.2 | 573.2 / 71.5 | GPU1 (`21.9 GiB + MTP`) spills slightly to PCIe x2 |
| `22,18` (`r0.5`, 12T) | 304.6 / 79.5 | 691.9 / 70.1 | 575.1 / 71.0 | More GPU1 spill |
| `23,17` (`r0.5`, 20T) | 318.3 / 89.8 | 694.0 / 66.2 | 568.8 / 71.4 | 12 physical cores beat 20 SMT threads at 18K |

### Native Vision Verification (`MMI1`, `--vision-cpu`)

Test image (yellow rectangle on blue background, 146 prompt tokens): accurately answered `"A yellow rectangle on a blue background."` at `79.9 tok/s` (`22/29` MTP draft tokens accepted).
