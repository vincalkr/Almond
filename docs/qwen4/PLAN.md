# Qwen4-35B-A3B on `src/qwen` (plan 2026-12-04, done: `local/qwen4-local.json`)

Qwen4-35B-A3B (Apache 2.0, released 2026-12-03/04) is the architecture of Qwen3.8-Flash-Next (`qwen4exp` in
llama.cpp: Gated DeltaNet with Qwen Sparse Attention every fourth layer, hyper-connections, the PLE n-gram table, an
MTP block) at a smaller shape. `src/qwen` runs Flash-Next with most dimensions fixed at compile time
(`core::kCompiledGeometry`, `geometry_unsupported` refuses any other shape), so the work is to make the kernels run a
second compiled shape without changing Flash-Next's.

## The two shapes (Qwen/Qwen4-35B-A3B `config.json` against `core::ModelGeometry`'s defaults)

| field | Flash-Next | Qwen4-35B-A3B |
| --- | ---: | ---: |
| n_embd | 2560 | 2048 |
| n_layers | 48 | 40 |
| ssm_v_heads (value_dim) | 48 (6144) | 32 (4096) |
| ssm conv channels | 10240 | 8192 |
| n_head / n_head_kv | 24 / 2 | 16 / 2 |
| hc_lr | 320 | 256 |
| n_expert / used | 512 / 10 | 256 / 8 |
| n_ff = n_ff_shexp | 640 | 512 |
| PLE layers, embed dim | (Flash-Next's) | [2], 2048 |
| same | state 128, k_heads 16, head_dim 256, n_rot 64, indexer 4 x 128, block 4, top-k 2048, hc 4, eps 1e-6, vocab 248320 | |

## The n-gram (PLE) table

Same hash as Flash-Next (ngram_size 3, 8 heads per n-gram, 16 heads, conv 4), on layer 2 only. What changes is
`kernels/ngram.hpp`'s shape: a row is n_embd / 16 = 128 values (Flash-Next 160), so an IQ4_NL row is 72 bytes (90) and
the table about 160 M rows (11.52 GB / 72; to be read from the file). The hash constants (`ngram_vocab_size_base`
10M, `split_ngram_parts` 128) are checked against the new GGUF's metadata, not assumed. Unsloth ships the table as
IQ4_NL (in the Q4_K_XL's shard 2), Q5_1, Q8_0 and BF16 (`engram/`); every one is a format `ple_formats()` reads, at
160 values a row today. Q8_0 (21.8 GB) fits in RAM: measure it against IQ4_NL (KL from Q8_0, tok/s).

Read from the UD-Q4_K_XL GGUF (2026-12-04): `per_layer_token_embd.weight` IQ4_NL [128, 160,003,584] alone in shard
2; `ple.layers` [1], `ple.layer_multipliers` and `ngram_size` the same values as Flash-Next's file; the head vocab
sizes start at 10,000,019 (Flash-Next 20,000,003), read from `ple.head_vocab_sizes` / `ple.head_offsets`.

Other facts of the file: `block_count` 41 = 40 layers + the MTP block in the file (`blk.40.nextn.*`,
`nextn_predict_layers` 1); experts Q4_K / Q5_K / Q6_K (24 layers gate/up Q4_K, 17 Q5_K), shared experts and
attention Q8_0 (the first layer Q5_K), the indexer and PLE projections BF16, `output.weight` Q6_K; attention
`attn_qkv_gate` [2048, 12288] on the 30 GDN layers.

## Approach

- Kernels that fix a dimension take it from a geometry tag (template parameter) and are instantiated for both
  shapes; the host picks the instance from the file's `ModelGeometry`. Flash-Next's instances are the same code with
  the same constants: its output must stay identical (the 64-token one-shot check of docs/MODELS.md and PPL on
  `local/glm-ref/doc.txt`).
- `geometry_unsupported` accepts either compiled shape.
- Files: `models/qwen4-35b` (`local/fetch.sh qwen4`, `qwen4-mtp`, `qwen4-vision`, `qwen4-q8` for KL). With UD-Q4_K_XL
  the trunk and the experts (about 24.7 GB with shard 1) fit across two cards or one card with experts in RAM; the
  n-gram table (IQ4_NL, 11.5 GB, shard 2) is read from the SSD or RAM as Flash-Next's.
- Reference: upstream llama.cpp's `llama-server` on the same GGUF (prefill / decode tok/s, KL from Q8_0).

## Status

- [x] fetch.sh items
- [x] tensor types and metadata of the GGUF read
- [x] the qwen path compiled for either shape (`ALMOND_QWEN_GEOMETRY`, `build-qwen4`); Flash-Next's 64-token check unchanged
- [x] pack (`tools/qwen/iq_pack.py`: merged tensors split, the in-file MTP block left out)
- [x] MTP drafter (below, "MTP drafter and 256K")
- [x] prompt path tuned for 2048 x 512 (below, "The prompt path": 3,141-3,694 tok/s)
- [x] configuration, router entry, measurements (`local/qwen4-local.json`, `qwen4-35b-a3b-q4`; images, thinking
  levels and several requests at once in the sections below and docs/MODELS.md)

## First measurements (2026-12-04, UD-Q4_K_XL, greedy, the same token ids to both)

Prompts: slices of `local/glm-ref/long-docs.txt` (tokens 1000-12000 and 1000-31635) in a "Summarize" chat turn, 256
tokens generated; each engine fresh. llama.cpp master 1579b02 (with #33626), HIP, `-ngl 999 -fa on -c 40960
-ot per_layer_token_embd=CPU` on cards 0 and 1, through `/completion`, two runs a size. Almond `build-qwen4`, card 0
only, experts in VRAM (8,589 slots of 10,240) and RAM, `--spec 2` (no MTP yet: suffix drafts only), `--kv int8`,
one run a size; no other engine on the cards during these runs.

| prompt | llama.cpp prefill | Almond prefill | llama.cpp decode | Almond decode |
| --- | ---: | ---: | ---: | ---: |
| 11,020 tokens | 3,420 / 3,732 tok/s | 1,328 tok/s | 50.2 / 50.5 tok/s | 75.8 tok/s (1.17 tokens a round) |
| 30,655 tokens | 3,736 / 3,855 tok/s | 1,443 tok/s | 45.6 / 47.9 tok/s | 89.0 tok/s (1.45 tokens a round) |

Decode: ahead with the suffix drafts (75.8 / 1.17 = 65 tok/s a verify round). Prefill: 2.6x behind; Flash-Next's
prompt-path tuning (hipBLASLt table, gemm picks by shape, the 2560 x 640 expert fast paths) does not cover
2048 x 512 yet.

## KL from Q8_0 (2026-12-04)

The text: the first 60,000 bytes of `local/glm-ref/long-docs.txt`, 4 chunks of 4,096 tokens (llama.cpp's tokens, from
its `--kl-divergence-base` file), scored on positions 2048-4094 of each chunk as `llama-perplexity` does: 8,188
positions. Almond's rows from `--dump-prompt-logits` (new, opt-in: the decode's head on every final row the prompt
path reports); the KL computed against llama.cpp's stored log-probabilities, or between two Almond dumps.

| reference -> candidate | mean KLD | median | 99% | PPL ref -> cand |
| --- | ---: | ---: | ---: | --- |
| llama.cpp Q8_0 -> llama.cpp UD-Q4_K_XL | 0.0289 | 0.0098 | 0.246 | 4.6345 -> 4.6358 |
| Almond Q8_0 -> Almond UD-Q4_K_XL | 0.0280 | 0.0083 | 0.275 | 4.6564 -> 4.6236 |
| llama.cpp Q8_0 -> Almond Q8_0 (same weights) | 0.1635 | 0.1389 | 0.523 | 4.6345 -> 4.6564 |

The quantization costs the same in both engines. The two engines disagree on the same weights, and the disagreement
is llama.cpp's arithmetic: layer 0 of the 4-token prompt "The capital of France" against a float64 computation from
the GGUF's own weights (Almond's tensors from `ALMOND_PREFILL_DUMP_GDN`, llama.cpp's from llama-debug):

| tensor | Almond vs exact | llama.cpp vs exact |
| --- | ---: | ---: |
| the attention half's hyper-connection mix | 1e-4 | - |
| `attn_qkv` product | 1.4e-4 | 2.7-3.1e-3 with its q8_1 activations (emulated) |
| GDN conv output, value part | 0.9-1.2e-4 | 0.85-1.5e-2 |

llama.cpp quantizes the activations to q8_1 for its MMVQ/MMQ products; over 40 layers and the expert choice that
noise is the KL above, and the same drift shows on Flash-Next (llama.cpp's l_last against Almond's per-layer taps).
So llama.cpp's Q8_0 is not a reference for Almond's KL: Almond's own Q8_0 is. Not checked against a float reference
past layer 0 (the BF16 GGUF, 111 GB, does not fit beside the rest).

## The prompt path (2026-12-04)

`ALMOND_PREFILL_TIMING=1` at 11,019 tokens (card 0, `--kv int8`): 7,953 ms before. Each step, measured in turn:

| change | GPU timeline | what moved |
| --- | ---: | --- |
| none (the qwen path's defaults) | 7,953 ms | |
| `ALMOND_PF_GEMM=1 ALMOND_PF_SWITCH_MIN_T=4096` (Flash-Next's configuration) | 5,917 ms | GDN / QSA projections |
| `local/hipblaslt/gfx1100-qwen4-hipblaslt-100500-local.txt` (tune_hipblaslt on Qwen4's shapes: Flash-Next's list with 2560 -> 2048, 10240 -> 8192, 320 -> 256, 6144 -> 4096, 12288 -> 8192, 640 -> 512, 1280 -> 1024; 29 of 33 kept) | 3,913 ms | experts gate/up 1,571 -> 510, down 707 -> 306, hc up 301 -> 58 |
| `ALMOND_HIP_WMMA=1` (the int8-KV prompt attention on matrix cores, off by default on gfx11) | 3,498 ms | qsa attn 1,141 -> 404 |

Quality of the matrix-core attention, KL from Almond's Q8_0 (fp16 KV) over the 8,188 positions above, `--kv int8`:
FP32 attention 0.0281 (PPL 4.6223), matrix cores 0.0273 (PPL 4.6199): kept. `ALMOND_PA_FAST=1` (qsa attn 404 -> 247 ms)
is not: against the matrix-core kernel on the 11K prompt, KLD 0.212 and the same top token at 87% of the positions.

Through the one-shot binary with `local/qwen4-local.json`'s settings, the prompts of "First measurements", two runs:

| prompt | prefill | decode |
| --- | ---: | ---: |
| 11,020 tokens | 3,141 / 3,133 tok/s | 86.5 / 86.6 tok/s |
| 30,655 tokens | 3,685 / 3,694 tok/s | 88.1 / 88.3 tok/s |

(llama.cpp: 3,420 / 3,732 and 3,736 / 3,855 prefill, 50 and 46-48 decode.) Those prompts wrap the text in a chat turn:
their PPL is about 100 in llama.cpp too (98.9 at -c 2048, the special tokens parsed), so they measure speed, not
quality.

## MTP drafter and 256K (2026-12-04)

The draft block is the checkpoint's own: Qwen/Qwen4-35B-A3B at 849378c8 carries the same 31 `mtp.*` tensors as
Flash-Next, so `tools/qwen/mtp_fetch.py --model qwen4` reads them (1.7 GB of range reads from 3 shards; their SHA256
recorded from two independent fetches that agreed on all 31), `mtp_pack.py` packs them with Q2_0 experts and
`mtp_rt.py` (now sized from the tensors) lays them out: `models/qwen4-mtp`, 0.3 GB; `local/fetch.sh qwen4-mtp`.
The draft vocabulary is Flash-Next's (`tools/qwen/data/draft_vocab.bin`: the same tokenizer).

The one-shot binary, card 0, 262,144 context, int8 KV, greedy, 256 tokens:

| prompt | `--spec 2` (suffix drafts) | `--spec 4 --mtp models/qwen4-mtp` |
| --- | --- | --- |
| 11,020 tokens | 90.3 tok/s, 1.32 tokens a round | 133.7 tok/s, 2.64 tokens a round (55% of drafts) |
| 30,655 tokens | 94.2 tok/s, 1.43 tokens a round | 129.7 tok/s, 2.67 tokens a round (56%) |

Without MTP two runs give the same 256 tokens; with it the text departs at token 21 / 152 (both summaries read
right): the 6-row verify window sums in another order than the 4-row one, so a near-tie can turn. Flash-Next's
production configuration does the same (with and without its MTP block the 11K prompt's answers differ from token 1).

`local/qwen4-local.json`: 262,144 context, `--spec 4 --mtp models/qwen4-mtp`, `--vram-reserve-mib 700` (at 400 the
server warned of 444 MiB free at a request's start; 700: no warning, 8,367 expert slots). Through the server
(`serve_qwen.py`, a 38-token question, 1,500 tokens, temperature 0): 133.7 tok/s, 889 of 1,837 drafts accepted.
A prompt near 256K is not measured yet (the test text has 31K tokens).

## The MTP weights of 2026-12-07

Qwen replaced all 31 `mtp.*` tensors (Qwen/Qwen4-35B-A3B e45bb952, "Update MTP weights (1207)", child of 849378c8;
nothing else changed in the checkpoint). `tools/qwen/mtp_fetch.py` now pins e45bb952 and its SHA256 (two
independent fetches agreed on all 31, none equal to the old ones); the same `mtp_pack.py --experts q2_0` and
`mtp_rt.py`, the same layout (`dense.txt` identical) and draft vocabulary: `models/qwen4-mtp`. The old block stays
readable with `ALMOND_MTP_REVISION=849378c8db0d4537b7c6731738147378729d8920` (unchecked).

Through the server (`local/qwen4-local.json`'s settings on port 8151, card 0, without the expert map and the h2d
counter), four questions without thinking (Python code, a CPU cache explanation, an Italian short story, a C++ LRU
cache), up to 1,500 tokens each, temperature 0, two runs a block, alternated old / new / old / new:

| block | decode | drafts accepted |
| --- | ---: | ---: |
| 849378c8 (old) | 108.2 / 109.7 tok/s | 39.2% / 40.4% |
| e45bb952 (new) | 125.2 / 128.5 tok/s | 50.7% / 52.4% |

+17% decode. Per question (new against old, the two runs' range): code 148-155 against 121-126 tok/s, the cache
explanation 125-126 against 103-104, the story 76-78 against 70. Unsloth's numbers on llama.cpp (B200, Q8_0 or
in-GGUF MTP, 3 drafts) are +15-21%; here the experts stay Q2_0 (`mtp_rt.py` writes only that layout, so a Q8_0
expert arm needs engine work and is not measured). The verify decides every token, so the distribution is the
model's; the greedy texts differ between runs as before (the verify window's summing order).

## Images, the encoder on demand (2026-12-04)

As GLM, Inkling and Flash-Next: the encoder (Qwen4's mmproj BF16, `qwen3vl_merger` as Flash-Next's, 1,152 wide, out
2048) runs on card 0 only while a request's pictures are encoded, in the expert cache's memory the engine lends it
(`--vram-elastic`; the server's VLEND / VRECLAIM), with Flash-Next's precision settings (`f32_matmul`,
`no_flash_attn`). Its text side is `models/qwen4-35b/Qwen4-35B-A3B-vocab.gguf` (`tools/qwen/vocab_gguf.py`: shard 1's
metadata, no tensors, pre-tokenizer `qwen35`): build-vision's llama.cpp refuses "qwen4" (`local/fetch.sh
qwen4-vision`). The encoder needs 1.58 GB at 300 image tokens (`almond-vision --measure`).

Through the server (`local/qwen4-local.json`): a picture (llama.cpp's banner) described right in Italian, 322-token
prompt 648 ms. Card 0 (rocm-smi): 25.13 GB after a text request, 25.13 GB (one sample 25.65 GB) while the picture was
encoded, 25.13 GB after it and after the next text request. Text decode, 600 tokens: 128.5 / 136.5 tok/s before the
picture, 136.9 / 140.2 after: the experts are back.

## Thinking levels and sampling, per Qwen4's model card (2026-12-04)

Qwen/Qwen4-35B-A3B's card ("Thinking Control", "Best Practices"): levels xhigh, high (the default), low, off
(enable_thinking false); preserve_thinking on by default; sampling with thinking 1.0 / 0.95 / top_k 20 / presence 0,
without it 0.7 / 0.8 / top_k 20 / presence 1.5 - the same as Flash-Next's, which serve_qwen.py already applies. The
levels were Flash-Next's (medium, default xhigh), and Qwen4's template refuses medium. `serve_qwen.py` now takes
Qwen4's when the configured template is Qwen4's ("Supported efforts are xhigh, high, low and off"): /health lists
off / low / high / xhigh, default high; a client's medium is high, max xhigh; Anthropic's budget under 2K tokens low,
under 16K high, else xhigh; the effort line is the template's own ("Reasoning effort is set to <level>."). Rendered:
no level and medium / high give "high", off closes `<think></think>`. Through the server, "how many primes between 1
and 50": every level answered 15; reasoning 63 characters at low, 96-232 at high / default, 261 at xhigh, none at off.

The n-gram table is read: one 4,095-token chunk of `long-docs.txt`, PPL 5.4906 with the IQ4_NL table of the
UD-Q4_K_XL's shard 2 (the configuration's), 5.5031 with Unsloth's Q8_0 table (`--ple-gguf
models/qwen4-35b/Qwen4-35B-A3B-engram-Q8_0.gguf`; the engine now takes a file holding the table alone). One chunk: the
Q8_0 table is not shown better; the configuration keeps the IQ4_NL one.

## The n-gram table as Q8_0 (2026-12-08)

KL from Almond's Q8_0 model (the 4 chunks and 8,188 positions of "KL from Q8_0" above, `local/qwen4-kl/ple_kl.sh`),
the UD-Q4_K_XL with each table, nothing else changed:

| reference -> candidate | mean KLD | median | 99% | same top | PPL cand |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 -> UD-Q4_K_XL + its IQ4_NL table (shard 2) | 0.02739 +/- 0.00082 | 0.00835 | 0.259 | 92.37% | 4.6256 |
| Q8_0 -> UD-Q4_K_XL + Unsloth's Q8_0 table (`engram/`) | 0.02635 +/- 0.00075 | 0.00819 | 0.251 | 92.37% | 4.6359 |
| Q8_0 table -> IQ4_NL table | 0.01646 | 0.00468 | 0.145 | 94.57% | - |

Two runs of the same arm give the same logits byte for byte (KL 0), so the difference is the table's. The Q8_0 table
(21.8 GB, rows of 136 bytes against 72) is now the configuration's (`--ple-gguf`); the residency policy still puts it in
RAM when it fits beside the expert arena (20.3 GiB, loaded in 4.7 s here) and reads its rows from the SSD otherwise
(a row read is one 4 KB block either way). BF16 (about 41 GB) not measured: what is left between Q8_0 and BF16 is a
fraction of the 0.001 above, and it would not fit in RAM beside the rest.

Shard 2 of the UD-Q4_K_XL holds only the IQ4_NL table, so it is no longer needed: with `--ple-gguf` the engine opens the
model from the shards that are on disk (each still checked to be that shard of the model; a tensor of an absent shard
is refused where it is looked up), and without `--ple-gguf` a missing shard is an error as before. `iq_pack.py
--last-shard 1` builds the pack from shard 1 alone: the same files as from both shards (conversions.json lists one
source fewer). `local/fetch.sh qwen4` downloads shard 1 and the Q8_0 table (46.5 GB); the `qwen4-ngram-q8` item is
folded into it. Checked: the prompt logits with shard 2 removed are the same bytes as with it present and the Q8_0
table; a request through the router answers.
