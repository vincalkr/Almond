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
- Layers: one column per group of layers with the same tensors and the same result types (Qwen4-35B-A3B with a
  single base type: A 29 linear-attention layers, B layer 1 with the PLE projections, C 10 attention layers, D the MTP
  block - 4 columns for 41 layers), one row per tensor kind the plan quantizes, by family; the groups' layers and
  sizes are listed above the table, with the tensors outside the layers (embeddings, output, PLE table, an mmproj's
  patch embedding and projector) and the kinds kept as they are (norms, routers, small float tensors).
  Clicking a cell (or Enter on it) opens a type menu for that tensor kind on that column's layers; clicking a column's
  name, one for every quantized tensor of those layers. Each type shows its bpw, whether it needs an imatrix, which
  one the cell has now and, for Qwen4 / Flash-Next, whether Almond's engine would refuse it there (experts down
  Q4_K, for one). The pick becomes a rule (`kinds`, `layers`, `type`, added last so it wins); picking again for the
  same tensors and layers replaces that rule instead of adding another; when such a rule exists, the menu's first
  entry removes it (back to the other rules and the base type). ctrl+z undoes the last change to the rules (a menu
  pick, Add, Replace, Delete, a move, a preset or a recipe opened), up to 100 steps. "one column per layer" shows each layer on
  its own (41 columns for Qwen4-35B, scrolled sideways) to set a single layer. An mmproj's `v.blk.N` / `a.blk.N` tensors
  count as layers, their kinds keep the prefix (`v.attn_qkv`).
- Tensors: every tensor with its shape, source type, result, size and the rule that set it.
- The default recipe is base Q4_K. When a model opens with it untouched (no rules, no recipe opened or given with
  `--recipe`, nothing undone) and its Almond engine has no Q4_K kernel for an expert role, the base becomes the first
  of IQ4_XS, Q4_0, Q5_K, Q6_K, Q8_0 the engine runs there, and the status line says so: Qwen4-35B opens at IQ4_XS
  (no Q4_K experts down in `src/qwen`); Qwen3.8-27B and GLM keep Q4_K.
- imatrix: the field below "imatrix" lists the imatrix files under `models/` and `local/quant/` (`*imatrix*.gguf`,
  `*.imatrix`); when the field is empty and the source's own `models/<folder>` holds exactly one, it is filled with
  it (Unsloth's `imatrix_unsloth.gguf`, fetched with `./almond-fetch REPO -x imatrix`), never with another model's.
  Tensors the imatrix has no data for stop a real run when their type needs it: llama-quantize refuses IQ1_S,
  IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS without data ("Missing importance matrix ... in a very low-bit
  quantization"), except on `token_embd` and `output`; ggml itself asserts the data for IQ1_S, IQ2_XXS and IQ2_XS on
  every tensor, those two included (`ggml_quantize_requires_imatrix`, a crash, not a message). almond-quant reads
  the imatrix's own tensor list (`qc.imatrix_gaps`), names those tensors in the summary, marks their cells `!` in
  Layers and refuses Make the GGUF until they get another type; `f` gives them Q2_K (the nearest type without the
  need, 2.62 bpw), one rule per set of layers (ctrl+z undoes). A run that fails leaves no partial GGUF behind.
  2026-12-09, Qwen4-35B BF16 with Unsloth's imatrix and an IQ1_S base: 21 such tensors (the MTP block, layer 40,
  `output_hc_down` / `output_hc_up`, `output`, `token_embd`); `f`, then Make the GGUF with "prepare for Almond"
  unticked: 17.61 GiB on the CPU in about 6 minutes (532 tensors IQ1_S, 21 Q2_K, the PLE table IQ4_NL by
  llama-quantize's own fallback). The first attempt, before `output` and `token_embd` were counted, crashed in
  ggml on `output.weight`. Not run: Almond's `src/qwen` has no IQ1_S expert kernel, and the llama.cpp built here
  (`build-inkling`) does not know Qwen4's pre-tokenizer.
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

## Prepare for Almond

Almond's engine does not run a GGUF as it is: `src/qwen` reads a pack made from it (`tools/qwen/iq_pack.py`: where
each expert is, the float tensors in the form its kernels read, the tokenizer) and serves the quantized tensors from
the GGUF. `tools/quant/almond_target.py` does that for a GGUF almond-quant makes, for the shapes `src/qwen` runs:
Qwen4-35B-A3B (qwen4exp, n_embd 2048, `build-qwen4`, from `local/qwen4-local.json`) and Qwen3.8-Flash-Next (n_embd
2560, `build-hip-fused`, from `local/qwen-local.json`). `src/qwen35` reads the GGUF as it is, so for Qwen3.8-27B
(qwen35, n_embd 5120, 65 layers) the step is the configuration alone: from `local/qwen27-local.json` (one card) for
a GGUF up to 18 GiB, `local/qwen27-q8-local.json` (two cards, `--tp`) above; its in-file MTP block comes along
when the source has it, the tokenizer is the template's, the router entry `{"model": "qwen27", ...}`.
SenseNova-Loop-9B is not prepared: llama-quantize does not know `sensenova_loop`. Other models get the GGUF only
(docs/QUANT_ENGINES_PLAN.md).

- The Quantize tab (and the summary) says whether the Almond engine for the model runs the plan's types, for
  every engine, not only the one prepare exists for. The lists are read from the engine sources when asked
  (`tools/quant/engine_types.py`; `python tools/quant/engine_types.py` prints them): `src/qwen` its
  `iq_kernels.cu` (`ALMOND_GU_FMTS` / `ALMOND_D_FMTS` within `is_iq()`, `ALMOND_MMVQ_FMTS`) and `ngram.cpp`'s
  `kPleFormats`; `src/ds41` the shared `src/kernels` and its fork formats; `src/glm` `glm_fast.cu`'s
  `moe_supported()`; Inkling's `ink_native.hip` `row_bytes()`; `src/qwen35`, Hy4's GGUF path, the image encoders
  and the embedding model go through ggml, which has every type. On 2026-12-09 every model GGUF in `models/` that
  runs today passed against them (`python tools/quant/engine_types.py check`). Since 2026-12-09 `src/qwen` also takes
  BF16 and F16 experts (gate/up and down): the user picks them knowing the size (Qwen4-35B's experts in BF16 are
  64.4 GB, more than two cards: most of them are read from RAM). For `src/qwen` a dense matrix outside the MMVQ list is a warning (the engine skips it, it does not
  refuse it), and the in-file MTP block is not checked (the pack leaves it out).
- The type menus mark two different things. "impossible here": the type's block does not divide the rows (Qwen4's
  PLE table has rows of 128 values, so no 256-value type; Inkling's experts down rows of 1152, likewise); llama-quantize
  writes another type there, whatever the engine. "x <engine>: no kernel for it yet": possible, but that engine has no
  kernel for it in that role (Qwen4's experts down Q4_K). docs/QUANT_ENGINES_PLAN.md is the plan for the second kind.
- "then prepare for Almond" (ticked by default) runs after the GGUF: with refused types the GGUF is not made
  unless it is unticked. "Prepare for Almond" does it for the GGUF already at the output path.
- It writes `<name>-pack/` beside the GGUF (`iq_pack.py --compat-bf16`, as `local/fetch.sh` does for Unsloth's
  file), then `local/<name>-local.json`: the template with `--pack`, `--native`, the tokenizer, the model name, the
  log, the conversation folder and the monitor files changed, `--ple-gguf` dropped (the table is in the GGUF), the
  expert profile copied from the template's (the routers stay float, so the ranking is the model's), MTP and image
  encoder as in the template; and adds `{"model": "qwen", "config": ...}` to `local/router.json`. Nothing existing is
  overwritten. Then `./almond serve --model qwen --config local/<name>-local.json`.

2026-12-09, Qwen4-35B-A3B BF16 (105.06 GiB) with an IQ4_XS base: the check passes (Q4_K as base: refused, its
down experts); llama-quantize 252 s, 28.6 GiB; pack 8 s (901 tensors, 253 served from the GGUF, 383 converted:
80 exact, 303 rounded to BF16, max |err| 0.015); the configuration made from `local/qwen4-local.json`. Served on
card 0: ready in 9 s; "capital of Italy, one word" -> "Rome"; a Fibonacci function request reasoned coherently
(400 tokens, all thinking: the limit); decode 107-153 tok/s with MTP (drafts accepted 262 of 413). A load and
sanity check, not a quality measurement: KL and the suites are `./almond-bench`.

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

2026-12-09, Qwen3.8-27B Q8_0 (27.04 GiB) with an IQ4_XS base, on the CPU only (no card used): the check passes
(`src/qwen35`, ggml); llama-quantize 138 s, 13.53 GiB, the MTP block kept; the configuration from
`local/qwen27-local.json` (13.53 GiB is under 18); `./almond serve --model qwen27 --config ... --describe` reads it
without loading the model (196608 context, the reasoning levels). Not served yet: that needs a card. (Requantizing
from Q8_0 is the test's shortcut; a real recipe starts from BF16.)
