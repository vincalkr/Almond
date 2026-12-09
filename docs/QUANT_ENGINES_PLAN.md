# Every quantization type on every Almond engine (plan, 2026-12-09)

The goal: a GGUF made by `./almond-quant` with any type it offers (`tools/quant/quant_core.py` `TYPES`), on any
tensor, runs on Almond's own engine for that model, after "Prepare for Almond" (docs/QUANT.md). Today almond-quant
makes the GGUF for any architecture llama.cpp knows; whether Almond can serve it depends on the engine, and
"Prepare for Almond" exists for `src/qwen` only.

Nothing here is measured yet except where it says so. Each step ends with its numbers (correctness, KL, speed) in
the engine's own docs, and no step changes what an existing configuration runs (AGENTS.md: default path as it was).

## Where each engine stands (read from the code, 2026-12-09)

| Engine | Models | How experts / matrices are computed | Types it takes | Prepare step |
| --- | --- | --- | --- | --- |
| `src/qwen` | Qwen4-35B-A3B, Qwen3.8-Flash-Next | grouped expert kernels, its own copy of `iq_kernels.cu` (7,064 lines) | experts gate/up 16, down 11 of llama-quantize's types (docs/QUANT.md); dense: the MMVQ list | yes (`almond_target.py`) |
| `src/ds41` | DeepSeek-V4.1-Flash | the shared `src/kernels/cuda/iq_kernels.cu` (3,738 lines) + fork formats (`fork/fork_fmt.cuh`) | down also IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, Q4_K, Q2_K, Q3_K, MXFP4 | no; its pack is GSQ-RCO's (`ds41_pack_meta.py`, geometry overlay) |
| `src/glm` | GLM-5.3-Flash | its own copy of `iq_kernels.cu` | the i-quants (IQ1_S...IQ4_XS, Q2_0) and Q3_K only: no Q4_K/Q5_K/Q6_K, no Q4_0/Q5_0/Q8_0 | no; pack by `tools/glm/iq_pack.py` |
| `src/qwen35` | Qwen3.8-27B, SenseNova-Loop-9B (dense) | ggml graph on ggml-hip | every type ggml-hip has (all of llama-quantize's) | no; it reads the GGUF as it is |
| `src/hy4` | Hy4-flash | ggml `mul_mat_id` on the GGUF path; today's configuration reads the EXL3 pack | ggml's on the GGUF path; the Engram table a short list (`hy4_engine.cpp` "Engram table: unsupported type") | no |
| `src/inkling/native` | Inkling 2 Mini | its own HIP kernels, no ggml | F32, F16, BF16, Q8_0, NVFP4 (`ink_native.hip` `row_bytes`) | no |

The finding that shapes the plan: the grouped expert kernels exist three times (`src/kernels`, `src/qwen`,
`src/glm`), copied and then grown apart. The shared one already has most of what the other two lack.

## A limit no kernel removes

K-quants and the i-quants other than IQ4_NL store 256 values per block, Q2_0 64, the legacy quants and IQ4_NL 32.
A matrix whose row length is not a multiple of the block cannot use that type (llama-quantize falls back to another
type; that is the IQ4_NL of Qwen4's PLE table under a Q4_K recipe, rows of 128). Flash-Next's expert down rows are
640 wide, so its down takes 32-value types only. Removing that would mean padding the rows: a new format, not a
kernel. Step 0 lists the row lengths of every model so the menus say "not possible here" apart from "not built yet".

## Steps

0. **Common ground (tools only).**
   - `almond_target.py` per engine: target detection by architecture and shape, the type lists per role, the
     prepare step. The lists read from the engine sources (the `*_FMTS` macros, `is_iq`, `row_bytes`) by a small
     parser with a test, instead of copies that drift.
   - Per model, the row lengths of each tensor kind against each type's block: the menus mark "impossible here"
     (block) apart from "no kernel yet".
   - Done when: the menus are right for the six engines on the GGUFs in `models/`, checked against what each engine
     loads today.

1. **`src/qwen35` (dense: Qwen3.8-27B, SenseNova).** ggml already takes every type, so this is the prepare step
   (a configuration from `local/qwen27-local.json` / `local/sensenova-local.json` with the new GGUF; MTP and DFlash
   as they are) and a check that the engine's own kernels beside ggml (MTP head, KV) do not assume the shipped
   types. Cheapest step; shows the end-to-end path on a second engine.
   Done when: a recipe GGUF of Qwen3.8-27B in two or three unusual types (IQ2_S, Q3_K, Q5_1) is served, with KL
   against Q8_0 written down.

2. **`src/qwen` (Qwen4, Flash-Next): catch up with the shared kernels.** Decide by measurement between bringing
   the missing `Fmt<>`/`Split<>` entries and fork formats over into `src/qwen`'s copy, and making `src/qwen` use
   `src/kernels` (one copy less; larger change). Then: down IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q4_K,
   Q2_K, Q3_K, MXFP4; gate/up IQ4_NL, Q5_1, Q2_K, Q3_K, MXFP4; IQ1_S both (no kernel anywhere yet: ported from
   `third_party/llama.cpp/ggml/src/ggml-cuda/vecdotq.cuh`); the prompt path's dequantizers for the same.
   Flash-Next: the 32-value types only (above).
   Done when: each type gives logits matching a reference (CPU path or llama.cpp) on Qwen4-35B, its KL against
   Q8_0 is written down, existing packs run byte-identically.

3. **`src/glm` (GLM-5.3-Flash).** The same choice as step 2 for its copy; it lacks the K-quants and the legacy
   quants. Prepare: `tools/glm/iq_pack.py` on the new GGUF and a configuration from `local/glm-local.json`.
   Source: GLM's BF16 checkpoint is not in `models/` (to fetch; size to check before).

4. **`src/hy4` (Hy4-flash).** Check that the GGUF path still loads a full GGUF (the configurations moved to the EXL3
   pack on 2026-12-03); if so, its experts take ggml's types and the work is the Engram table's type list and the
   prepare step. If not, decide whether to keep a GGUF path at all.

5. **`src/ds41` (DeepSeek-V4.1-Flash).** The kernels are the most complete; the open part is the pack: today it is
   built for the GSQ-RCO GGUF and its geometry overlay. Prepare would have to produce that from any GGUF of the
   model. Source: DeepSeek's checkpoint is the largest (FP8, several hundred GB); a recipe GGUF from it needs the
   disk space first (246 GB free on 2026-12-09).

6. **`src/inkling/native` (Inkling 2 Mini).** Its own engine with five types. Each new type is a decode kernel, a
   matrix-core prompt kernel and an upload path: the most work per type. Order by use: the K-quants (Q4_K, Q5_K,
   Q6_K) and IQ4_XS first. A cheaper opt-in alongside: dequantize other types to Q8_0 at load (as Hy4's trunk does),
   which runs any type at Q8_0's size and speed (useful to measure a recipe's quality, not to save memory).

## Order and why

1 first (cheap, proves the path), 2 next (the model downloaded now, and it decides the kernel-copy question that 3
reuses), 3, 4, 5 by how much each model is used, 6 last (largest per type). Step 0 goes before all of them.

## Per type, in every step

- Correctness: logits of a fixed prompt against a reference, within the tolerance the engine's tests use.
- Quality: KL against Q8_0 and PPL on fixed documents (`./almond-bench`, `local/eval-lucebox/`); repeated runs, not a
  diff (AGENTS.md, reproducibility).
- Speed: decode and prefill tok/s against the type it replaces, on the configuration it would ship in.
- Unlock in almond-quant only after the three are written down.
