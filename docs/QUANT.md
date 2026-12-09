# almond-quant

Make your own quantization of a model, choosing the type of each tensor kind per layer, and get the GGUF.
`./almond-quant` (the files in `tools/quant/`). The quantizing is done by upstream llama.cpp's `llama-quantize` and
`llama-imatrix` from `build-inkling/llama.cpp` (`./build.sh` builds them; `ALMOND_LLAMA_CPP` points elsewhere).

## Recipes

A recipe is a base type and a list of rules. A rule names tensor kinds (`attn_q`, `ffn_down_exps`, ...) or
families (`attn`, `ffn`, `experts`, `shared`, `token_embd`, `output`, `other`), a layer range and a type; a later
rule wins over an earlier one, and a tensor no rule names gets the base type. Layer ranges: `all`, `0-3,40`,
`first:2`, `last:4`, `every:4`. `keep` leaves a tensor in the source's type; a type above the source's is lowered to
the source's (nothing is "up"-quantized).

```json
{"name": "dynamic-q4", "base": "Q4_K", "imatrix": "local/quant/model.imatrix",
 "rules": [{"kinds": ["attn"], "layers": "all", "type": "Q5_K"},
           {"kinds": ["attn", "ffn"], "layers": "first:1,last:1", "type": "Q6_K"},
           {"kinds": ["output"], "type": "Q6_K"}]}
```

The recipe is resolved to one type per tensor and written as anchored patterns (`^blk\.3\.attn_q\.weight$=q5_k`)
to a `--tensor-type-file`, so llama-quantize's own mixture decides nothing. On every change the plan goes through
`llama-quantize --dry-run` (about 0.1 s on a 26 GB model): the types, sizes and bpw shown are the ones it will write,
with its own exclusions (norms, routers, conv kernels, per-architecture lists) and its fallback for rows that are
not whole blocks (e.g. Inkling's `ffn_down_exps`, rows of 1,152: Q5_K becomes IQ4_NL). When the dry run fails (an
architecture upstream does not know, such as `sensenova_loop`) the interface shows its own estimate and says so.

The presets (`uniform-q4`, `uniform-q8`, `dynamic-q4`, `dynamic-q3`, `moe-experts-low`) are starting points to
edit, not measured recommendations.

## The interface

- Left: the source GGUF (F16/BF16 is best; a Q8_0 source is requantized and loses more), the recipe (preset,
  saved recipes, base type, imatrix path), the rule editor and the rules (`a` add, `Delete`, `ctrl+up/down` move).
- The "downloaded in models/" list holds every model GGUF under `models/` (what `./almond-fetch` downloaded among
  them): one entry per model, a split one by its first shard with the total size, only when every shard is there and
  none is still being downloaded (no aria2c `.aria2` file). mmproj (image encoder) and MTP files are in the list,
  marked `[image encoder]` and `[MTP]` (from the file name); imatrix, hidden and under-64 MiB (vocabulary-only) files
  are left out. Picking one loads it; Rescan reads the folder again.
- Layers: one row per layer, one column per kind, the type each tensor gets, coloured by bits. Clicking a cell
  sets the rule editor to that kind and layer.
- Tensors: every tensor with its shape, source type, result, size and the rule that set it.
- Quantize: the output path, the imatrix from a calibration text (`llama-imatrix`, on the GPU), the GGUF (`g`).
  The recipe is saved beside the GGUF as `NAME.recipe.json`; an existing file is never overwritten; a stopped
  run removes its partial file.

IQ1_* and IQ2_* need an imatrix (llama-quantize refuses them without one); the interface says so before starting.

Without the interface:

```bash
./almond-quant plan models/inkling2-mini/Inkling-2-Mini-Q8_0.gguf preset:dynamic-q4
```

```bash
./almond-quant run SRC.gguf local/quant/recipes/NAME.json OUT.gguf
```

```bash
./almond-quant imatrix SRC.gguf calibration.txt local/quant/NAME.imatrix
```

```bash
./almond-quant convert models/NAME-hf models/NAME/NAME-BF16.gguf --outtype bf16
```

## Checked

2026-11-28, Inkling 2 Mini Q8_0 (25.90 GiB) with `dynamic-q4`, 24 threads: 1 min 18 s, 14.0 GiB (14,303.87 MiB,
4.6025 bpw, the dry run's number); all 704 tensors of the file have the type the dry run gave; the file loads in
llama.cpp's `llama-perplexity` (PPL 6.35 over 4 chunks of 512 tokens of docs/BENCH.md, a load check, not a quality
measurement). Quality of a recipe: `./almond-bench` (KL divergence and the suites), not this tool.

2026-12-09, the list after an `./almond-fetch` of `unsloth/Qwen4-35B-A3B-GGUF` BF16 (three shards, 105.06 GiB):
16 entries, the BF16 among them as one; picked, it loads (qwen4exp, 41 layers, 56.38 B params) and llama-quantize's
`--dry-run` accepts it with a Q4_K base. No GGUF made from it yet.

2026-12-09, the same repository's MTP and image encoder through `quant_core.quantize_cmd` with a Q8_0 base:
`mtp-Qwen4-35B-A3B-BF16.gguf` 3,578.77 -> 1,903.40 MiB (8.51 bpw, the size of Unsloth's own Q8_0 MTP, 1.87 GiB),
`mmproj-F32.gguf` (arch `clip`) 1,703.53 -> 585.72 MiB (83 tensors Q8_0, the norms and 27 F16 tensors kept). Both
written without error; neither loaded by an engine yet.
