<h1 align="center">Almond - MoE and dense models on RX 7900 XTX</h1>

<p align="center"><b>DeepSeek-V4.1-Flash-1214, GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Hy4-flash and Inkling 2 Mini on one or two RX 7900 XTX, their experts across VRAM, pinned RAM and NVMe; the dense Qwen3.8-27B on one card</b><br>
Linux - ROCm/HIP - MIT</p>

A C++/HIP inference engine for large MoE models and dense ones, an OpenAI- and Anthropic-compatible server, a router
that serves every model at one address, and a terminal chat with an agent mode (also on Telegram). One executable,
`build-hip-fused/almond-engine`, runs DeepSeek, GLM, the Qwen models and Hy4; Inkling runs on Almond's own
engine `build-inkling/almond-inkling-native`.

- **DeepSeek-V4.1-Flash-1214** as [AtomicChat's GSQ-RCO pack](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)
  (IQ2_XXS/IQ2_XS/IQ1_M experts, the RCO layouts of ISTA-DASLab's 1017 pack with a 1214 importance matrix, seven
  shards, 249 GB with the IQ4_NL Engram table), read through the geometry overlay `DS41_META` (`src/ds41`).
  Every expert the model routes to is computed (no route bias), wherever it is: card 0's VRAM, the second card, an
  80 GiB pinned RAM arena, or the NVMe.
- **GLM-5.3-Flash** as the GSQ-RCO 3.5bit pack (137 GB) with its MTP draft block (`src/glm`).
- **Qwen3.8-Flash-Next** as [Unsloth's UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)
  (four shards, 111 GB) on two cards with at most 56 GiB of experts in RAM, with its MTP draft block from the BF16
  checkpoint (`src/qwen`).
- **Qwen4-35B-A3B** as Unsloth's Q8_0 (60 GB) on card 0 and RAM, the same path compiled for its shape
  (`build-qwen4`), with its MTP block (docs/qwen4/PLAN.md).
- **Qwen3.8-27B** (dense) as the [ISTA-DASLab GSQ-RCO IQ3_S GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)
  (11.28 GiB, its MTP block in the same file) on ggml graphs (`src/qwen35`); or
  [Unsloth's Q8_0](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) on two cards (`qwen27-q8`).
- **Hy4-flash** from [0xBakeer's EXL3 3.0 bpw pack](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-EXL3-3.0)
  (103 GB) read by Almond itself (`src/hy4`): the trunk made Q8_0 at load, the routed experts in EXL3, Tencent's MTP
  block and the DFly2 drafter, over both cards (docs/hy4/EXL3.md).
- **Inkling 2 Mini** as [Unsloth's UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (17.6 GB) on
  Almond's own engine (`src/inkling/native`, HIP, no ggml): 256K on one card, or 1M on two with Unsloth's DSpark
  drafter (docs/inkling/ENGINE.md).

The profiles (`./almond -m NAME`, the router's entries in `local/router.json`; a profile with an image encoder
downloaded switches to its `-vision` twin by itself):

| model | profile | cards | context | configuration |
| --- | --- | --- | --- | --- |
| DeepSeek-V4.1-Flash | `ds41` (default of `./almond serve`) | 2 (or 1: `--gpu 0`) | 256K | `local/ds41-local.json` |
| GLM-5.3-Flash | `glm` (default of `./almond`) | 2 | 256K | `local/glm-local.json` |
| Qwen3.8-Flash-Next | `qwen` | 2 | 256K | `local/qwen-local.json` |
| | `qwen-1m` (YaRN x4, not measured yet) | 2 | 1M | `local/qwen-1m-local.json` |
| Qwen4-35B-A3B | `qwen4-q8` (Q8_0, the experts card 0 does not hold in RAM) | 1 | 256K | `local/qwen4-q8-local.json` |
| Qwen3.8-27B | `qwen27` | 1 | 192K | `local/qwen27-local.json` |
| | `qwen27-q8` | 2 | 256K | `local/qwen27-q8-local.json` |
| Hy4-flash | `hy4` | 2 | 128K | `local/hy4-local.json` |
| | `hy4-256k` | 2 | 256K | `local/hy4-256k-local.json` |
| Inkling 2 Mini | `inkling` | 1 | 256K | `local/inkling-local.json` |
| | `inkling-1m` (with DSpark) | 2 | 1M | `local/inkling-1m-local.json` |

How each model is set up and measured: [docs/MODELS.md](docs/MODELS.md).

## Performance

The machine: two RX 7900 XTX (card 1 behind the chipset, an effective PCIe x2), Ryzen 9 9900X, 122 GiB RAM, PCIe 5.0
NVMe. Each line names when and how it was measured; the details are in the linked pages.

| model | decode | prompt | measured |
| --- | ---: | ---: | --- |
| DeepSeek-V4.1-Flash | 23.2-23.7 tok/s (300 tokens), 18.4-19.2 at 17K | 433-459 tok/s at 17K | one-shot, ROCm 7.14, 2026-10-26 ([V41_EXACT_FAST](docs/ds4/V41_EXACT_FAST.md)) |
| GLM-5.3-Flash | 33.8 tok/s | 492-510 tok/s at 18.9K | server, 2026-11-02 / 2026-11-28 ([MODELS](docs/MODELS.md), [HIPBLASLT_TUNING](docs/HIPBLASLT_TUNING.md)) |
| Qwen3.8-Flash-Next | 73.5 tok/s | 20K tokens in 23-25 s | server, 2026-11-28 ([MODELS](docs/MODELS.md)) |
| Qwen4-35B-A3B Q8_0 | 67.3 tok/s with MTP (113 tokens) | | server, 2026-12-14 ([MODELS](docs/MODELS.md)) |
| Qwen3.8-27B IQ3_S | 73.3 tok/s with MTP | | one-shot greedy, 2026-11-07 ([MODELS](docs/MODELS.md)) |
| Hy4-flash (128K) | code 32.2, prose 21.8 tok/s | 505-564 tok/s at 8.5K | server, 2026-12-05 ([EXL3](docs/hy4/EXL3.md)) |
| Inkling 2 Mini | 55-64 tok/s | 1,500 tok/s at 5.7K, 1,047 at 48K | server, 2026-11-24 ([ENGINE](docs/inkling/ENGINE.md)) |

Quality: DeepSeek reads ppl 10.37 on Lucebox's held-out set (the FP8 checkpoint itself 8.56); GLM PPL 13.51 over
4,080 tokens (13.44 without the late-layer miss skip); Qwen3.8-27B PPL 6.1552 against llama.cpp's 6.1542 on the same
text; Hy4's EXL3 pack KL 0.328 from a Q8_0 reference (the Maya-S GGUF it replaced: 0.535); Inkling KL 0.00557 from
its Q8_0; Qwen4 runs its Q8_0 itself (the UD-Q4_K_XL, KL 0.0280 from it, removed on 2026-12-14).

## Requirements

| | |
| --- | --- |
| OS, GPU stack | Linux, ROCm (10.2 here, since 2026-11-28) with `hipcc`, hipBLAS, hipBLASLt and `/opt/rocm/lib/llvm/bin/clang++` |
| GPU | RX 7900 XT / XTX (`gfx1100`); a second 24 GB card is used as an expert tier when present |
| RAM | 128 GB class (DeepSeek's engine holds ~94 GB with the 80 GiB arena) |
| CPU | x86-64 with AVX2 (AVX-512 used when present) |
| disk | on an NVMe for `models/`: DeepSeek ~250 GB (pack + Engram table + image encoder), GLM ~142 GB, Qwen3.8-Flash ~113 GB, Qwen4-35B-A3B ~38 GB, Qwen3.8-27B 13 GB (IQ3_S) or 29 GB (Q8_0), Hy4-flash ~113 GB (the EXL3 pack, MTP block, drafter, encoder), Inkling 2 Mini ~19 GB; `./almond models` shows what is there |
| tools | `cmake` >= 3.24, gcc, Python 3, curl, `aria2c` (faster downloads) |

## Quick start

```sh
./setup.sh                                   # tools, .venv, the models to download, the build, power-tune, each model's context
./almond -m glm                              # the chat (it starts the router on 127.0.0.1:8150); ./almond alone: the help
```

or by hand:

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # the server's Python packages
local/fetch.sh                                                        # the models: what is in models/, which to download
./build.sh                                                            # ggml, the engine, GLM's image encoder (tens of minutes the first time)
./almond serve                                                        # DeepSeek's server on 127.0.0.1:8150 (--model glm: GLM's)
```

- `./setup.sh --check` only says what is there. `local/fetch.sh` lists the models with their state in `models/` and
  asks which to download (DeepSeek's pack and FP8 Engram rows through their own scripts, GLM, its MTP block, both
  image encoders, the Qwen models); `local/fetch.sh --list` only lists. The quantization is chosen there: a model's
  quantizations are separate items (`qwen27` IQ3_S or `qwen27-q8` Q8_0), each with its
  own configuration and name in the router (`./almond -m qwen27-q8`). The list starts with
  this machine's cards, RAM and free disk, marks what does not fit (`[needs 2 cards of 24 GB]`) and ends with a
  suggestion for the machine.
- `local/fetch-rco-1214.sh` downloads the seven shards with `aria2c` (4 connections, `CONN`), checks them against the
  repository's SHA256SUMS, and writes the geometry overlay `local/rco-1214-meta/meta.gguf` with
  `tools/v41/ds41_pack_meta.py` when it is missing (its reference geometry is
  `local/rco-iq2xxs-meta/geometry-keys.json`, 8 KB, in the repo; the 1214 checkpoint's is the same).
- The Engram tables are the pack's own (iq4_nl, 144 bytes a row, in shard 3), read in place: on the 1017 pack they
  measured the same as the checkpoint's FP8 rows on Lucebox (ppl 10.33 against 10.37, KL 0.026).
- `./build.sh` builds the vendored ggml (`third_party/llama.cpp/ggml`) into `third_party/llama.cpp/build-hip`, the
  engine into `build-hip-fused`, the image encoders into `build-vision` (GLM, Qwen) and `build-vision-hy4`, and, once
  Inkling's model is downloaded, Inkling's engine `build-inkling/almond-inkling-native` and its encoder; `ROCM`, `GFX`, `JOBS`, `REBUILD_GGML=1`
  from the environment.
- `./almond serve` uses cards 0 and 1; `./almond serve --gpu 0` (or `--gpu 1`) one card, `--gpu 0,1` both. The number
  of cards
  picks the configuration: `local/ds41-local.json` (two cards) or `local/ds41-local-1gpu.json` (one);
  `--config FILE` uses that file. Other arguments go to the server (`./almond serve --port 8151`). `./stop.sh` stops a
  server started in the background (as Ctrl+C would, then kills what is still running after 30 s: `./stop.sh 10` another wait, `--no-force` never kills). Loading takes about a minute; the API is at
  `http://127.0.0.1:8150/v1` (OpenAI and Anthropic), the chat is `./almond` (below). Never expose the server beyond
  `127.0.0.1` without `--api-key`.

## Models, the router and the chat

`./almond serve` serves DeepSeek-V4.1-Flash; `--model glm`, `qwen`, `qwen27`, `hy4` or `inkling` another
model, `--config FILE` a given configuration (the table at the top lists them). `src/glm` and `src/qwen` are MIT
(`src/glm/LICENSE`, `src/qwen/LICENSE`). `local/fetch.sh` downloads and prepares the files.
`./almond serve --router` puts every model of `local/router.json` behind one address, as llama-server's
router mode does: `GET /v1/models` lists them with their status (loaded / loading / unloaded), context and thinking
levels (`reasoning_levels`, `reasoning_default`); `POST /models/load` / `/models/unload {"model": NAME}`; a request that
names another model loads it, stopping the one running once its requests are done (the cards hold one at a time:
GLM loaded in 32 s, DeepSeek in 38 s from the file cache). The others go to the loaded model; `--no-autoload` refuses
instead.
`./almond models` lists what is downloaded: each item of `local/fetch.sh` (its quantization and source in the
description), present / partial / missing, what its files take on the disk, the configurations that use it (and
whether the router lists them), then each folder of `models/` as du measures it and the free space
(`local/fetch.sh --tsv` is the table it reads), and last the names `-m` takes: one per `local/router.json` entry
whose files are there, with its model id, context, cards and configuration.

Besides the chat APIs, each model's server answers llama-server's `POST /tokenize` (`{"content", "with_pieces"}`),
`/detokenize` (`{"tokens"}`) and `/apply-template` (an OpenAI chat request -> the prompt the engine reads, its ids
with `"tokens": true`), which need no loaded model, and OpenAI's legacy `POST /v1/completions` (one prompt, a string
or token ids, without the chat template; stream or not; no logprobs, echo, suffix or n > 1: the engines return token
ids only). With `--batch-dir DIR` (or `"batch_dir"` in the configuration; off by default) it also has OpenAI's Batch
API: `POST /v1/files` (multipart, or the JSONL as the body), `POST /v1/batches`, `GET /v1/batches/ID`, `POST
/v1/batches/ID/cancel`, `GET /v1/files/ID/content` - the lines run one at a time only while no other request runs or
waits, each sent to the same server over 127.0.0.1, and a batch left in progress goes on at the next start
(`serve/batches.py`). Checked on Qwen3.8-27B (2026-12-08, `./almond serve --model qwen27 --whisper --tts --embed
--batch-dir local/batches`): `/tokenize` and `/detokenize` round trip ("100" is three tokens, Qwen3.8's one-digit
split), `/v1/completions` at 60.6 tok/s streamed and not, a
two-line chat batch answered "4" and "Roma".

`./almond` is the chat in the terminal (it starts the router when nothing answers, and stops it on leaving):

```sh
./almond -m glm                            # a conversation; /help lists the commands (./almond alone: the help)
./almond -m glm --think-level low -p "..." # one prompt, the answer on stdout (the thinking on stderr)
./almond --monitor                         # the server's state, refreshed every second (no web pages)
./almond --session-log                     # the servers it starts log every request and answer to local/session-log/<date>.jsonl
./almond --cwd DIR                         # the agent's working directory (default: the current one; /cd in the chat)
```

- `--agent` gives the model tools to read, write and edit files and run commands in the working directory (each
  write, edit and command asks first; `--yes` does not), and `web_search` and `web_fetch` (each asks before it runs
  too; `--no-web` leaves them out). The search goes to a SearXNG instance when `ALMOND_SEARXNG_URL` is set (its JSON API on;
  private, no key), to the Brave Search API with `BRAVE_API_KEY`, else to DuckDuckGo's HTML page (no key; it can slow
  down or refuse a client that searches a lot); `web_fetch` reads a page as text. Pages are given to the model as
  data, never as instructions. Checked with Qwen3.8-27B: "what is llama.cpp's latest release and what changes"
  searched, read the release page and the compare view, and answered from them.

- thinking: each model's own levels, from the client's words. GLM-5.3-Flash: low / high / max (its default; an
  Anthropic budget under 2K low, under 8K high, else max). Qwen3.8-Flash-Next and Qwen3.8-27B: off / low / medium /
  xhigh (its default; high and max are xhigh). DeepSeek-V4.1: off / low (50) /
  high (75, default) / max (100) or a number 1-100 (`none` is taken as off). `--nothink`, `--think`, `--think-max` (the model's most thorough level), `--think-level L`; `/think L`,
  `/nothink` in the chat. `/health` and `/v1/models` say which levels a model has.
- DeepSeek's sampling follows its cloud API (deepseek-flash): with thinking the temperature has no effect (1.0) and
  top_p is 0.95-1.0 (default 1.0); without thinking temperature 0-2 (default 1.0) and top_p 1.0; no top_k, min_p or
  penalties; an unset max_tokens is 8K without thinking, 64K with it, 128K at max effort.
  `ALMOND_DS41_FREE_SAMPLING=1` passes a request's values as they are.
- Qwen3.8-Flash-Next and Qwen3.8-27B follow their model card: thinking xhigh (the default) / medium / low, or off
  (`enable_thinking` false; a client's high or max is xhigh); sampling with thinking temperature 1.0, top_p 0.95, top_k 20, without it
  0.7, 0.8, 20 and presence penalty 1.5 (a request's own values win).
- GLM-5.3-Flash follows Z.ai's API: it always thinks, at low / high / max (default max; none, minimal and
  Anthropic's disabled are low, medium high, xhigh max); temperature 0-1 (default 1.0), top_p 0.01-1 (0.95), no
  penalties, top_k or min_p, at most 128K tokens out. `ALMOND_GLM_FREE_SAMPLING=1` and `ALMOND_GLM_THINK_OFF=1`
  (an Off level that closes the thinking at once: not Z.ai's, not measured) step outside it.
- sampling: `--temp`, `--top-p`, `--top-k`, `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--seed`,
  `--max-tokens`; `/set KEY VALUE` in the chat, `/set` alone shows them next to the model's defaults (`/props`).
- `/stats` (or `--monitor`): `GET /metrics` as text - state, speed, context, experts in VRAM, each GPU's load, VRAM,
  temperature and power, PCIe, CPU, RAM, disk, the conversation cache, the last requests and the totals.
  `/tokens` shows the same counts as a table, one line each for this conversation, its last request and the server
  since it started: requests, prompt tokens, how many the conversation cache gave back without reading them (with
  their share), the rest read, what was written, and the two speeds. `/forget` clears the conversation cache.
- on a terminal the last line is a status bar (a scroll region the chat scrolls above): reading the
  prompt a bar with tokens read / total and tok/s, writing the tokens, tok/s, the time and thinking or answer, idle the
  context in use, this conversation's cache hit and reused tokens (`cache hit 97%, reused 18.9M`), the thinking level
  and the model - one request's own numbers are in `/tokens`, so the line stays short; `-p` and piped output have none.
- `--agent` (or `/agent on`): the model gets tools - `read_file`, `write_file`, `edit_file`, `list_dir`,
  `run_command` (bash in the working directory, the output cut to 8 KB) - and the chat runs them until an answer
  without calls (at most 50 steps; Ctrl+C stops). Reads and listings inside the working directory go ahead; a write,
  an edit (shown as a diff first) or a command (shown first) asks y / n / a (always, for that tool, this session);
  a path outside asks y / n / a, and "a" allows only that one path, this session (never the whole tool: it would
  open the whole disk); `--yes` asks only for paths outside, which always ask. Without `--system` the agent gets a
  short English system prompt (`AGENT_PROMPT` in `tools/cli/almond_cli.py`): the machine and directory, how to use the
  tools, and to report figures as the tools printed them.
- `--tools NAMES` (or `all`; `/tools` in the chat; off by default, so the tool list and the engine's cache stay as
  they were): `grep` (ripgrep when installed), `glob`, `edit_files` (several replacements over one or more files,
  written together or not at all), `git` (read-only subcommands; the rest goes through `run_command`), `view_image`
  (a picture from the disk, to a `-vision` model), `memory` (notes per working directory in `local/agent-memory/`),
  `python` (an interpreter that keeps its variables; asks like a command) and `subagent` (a task done in a
  conversation of its own with the same tools, only its final answer comes back) - `tools/cli/agent_extra.py`.
  Checked with Qwen3.8-27B (`--tools all --agents-md`, 2026-11-29): `view_image` named the colour of a test picture,
  and `subagent` found the file and value asked with `list_dir`, `grep` and `read_file`.
- `--gui-use` (or `/gui on`; it turns the agent on): the model sees the screen and drives the mouse and keyboard -
  `gui_screenshot`, `gui_click`, `gui_drag`, `gui_type`, `gui_key`, `gui_scroll`, `gui_wait` - through the desktop
  portals (`tools/cli/gui_portal.py`; the desktop asks once which monitor). Each action asks y / n / a and answers
  with a new screenshot; a model that reads images. Checked with Qwen3.8-27B on GNOME 51 Wayland (2026-12-17): it
  clicked into a Text Editor window and typed a line. Details in docs/CHAT.md.
- `--agents-md`: AGENTS.md (else CLAUDE.md, AGENT.md, GEMINI.md) of each folder from the repository's root down to
  the working directory goes in the agent's system prompt, read once per conversation, each file named on the screen
  when loaded; without it, a `read_file` of such a file is named on the screen too.
- `--mcp-config FILE` (env `ALMOND_MCP_CONFIG`; `"mcp_config"` in `local/telegram.json` for the bot): the tools of
  the MCP servers in FILE, Claude Desktop's format (`{"mcpServers": {"name": {"command": ..., "args": [...]}}}` or
  `{"url": ...}`), named `server__tool`, through the server's own client (`serve/mcp.py`). The list is read once at
  the start, so it does not change under a conversation; each call asks y / n / a like a command (buttons on
  Telegram; `--yes` does not ask). Checked with Inkling 2 Mini and `serve/mcp_fake_server.py`: asked to add 1234 and
  4321 with the tool, it called `fake__add` and answered 5555.
- `/index DIR` (again: only the files that changed; `/index drop DIR`, `/index` lists them) puts a folder's text
  files and PDFs (pdftotext) in `local/doc-index.sqlite`, and the agent's `search_docs` (`--tools search_docs`) finds
  the passages nearest a query by meaning: EmbeddingGemma 2 (Q8_0, 310 MB, `local/fetch.sh embedding`) on the CPU
  through upstream llama.cpp's llama-server, which `serve/embed.py` starts at the first use. Without that model, by
  words (BM25 through SQLite's FTS5). A folder indexed before the model was there is read again by the next `/index`.
  `tools/cli/eval_docsearch.py` measures it on 28 Italian questions over `docs/` (mostly English;
  `local/eval-docsearch/questions.json`, each tied to a phrase of the passage that answers it). On 2026-12-06 (20
  files, indexed in 82 s with 16 threads) the answer was in the first 5 passages for 17/28 by meaning and 7/28 by
  words, in the first 10 for 21 and 10. Merging the words' results in (reciprocal rank fusion) gave the same 17 and 21
  with one first place less, also on the 5 questions that name a flag or a variable, so the search is by meaning
  alone. EmbeddingGemma 2 was chosen over Qwen3-Embedding-0.6B on an earlier set of 25 of these questions
  (2026-12-01): 17/25 against 11/25 in the first 5, 7,900 against 3,600 characters a second, 10 against 29 ms a
  query, although Qwen3's published multilingual MTEB is higher (64.33 against 61.36).
- With the embedding model's picture/sound encoder (`local/fetch.sh embedding`) `/index` reads photos and recordings
  too, found by what they show or say: "quanto ho speso al supermercato?" found a picture of a receipt, "appuntamento
  con il proprietario" a voice note (a small check on drawn pictures and Piper's voice, docs/ASSISTANT.md).
- On Telegram (`local/telegram.json`, both off by default): `"index_sent_files": true` puts every file sent to the
  bot into the same document search, and `"index_dirs": ["~/Documenti"]` keeps folders in it, read again at the
  start and every `"index_every_min"` minutes (30), only the files that changed, on a thread of their own. With
  either one the model has `search_docs` also with the agent off (it only reads) and is told to search the user's
  documents first when a question may be about them; `/index DIR`, `/index drop DIR` and `/index` in the chat.
  Checked on Qwen3.8-27B with the agent off (2026-12-08): a rental contract sent as a file was searchable 1 s
  later, and in a new conversation "con quanto preavviso posso lasciare l'appartamento?" made the model search
  ("preavviso disdetta contratto affitto recesso") and answer from its article 7 (six months, by registered letter),
  naming the file - the contract says "recesso" and "avviso", not "preavviso" or "lasciare".
- `ALMOND_NOTIFY=telegram,desktop` (either): a message on Telegram (the bot of `local/telegram.json`, to its first
  allowed user) or the desktop (`notify-send`) when an agent's background job ends, when an agent's turn took
  `ALMOND_NOTIFY_AFTER` seconds or more (120; its answer's start), and when a server batch ends
  (`tools/almond_notify.py`). Off by default.
- `/revert`: the files the agent wrote or edited in the last turn put back as they were (the last 20 turns kept, in
  memory; a file it created is removed); the model is told.
- Conversations: `/new` (the screen cleared, the current one saved first; `/clear` clears only the screen and the
  conversation goes on), `/save [NAME]`, `/sessions`, `/load N|NAME`, `/rename`,
  `/delete` (to the trash); they live in `local/chats/`, leaving saves too, `./almond -c` resumes the last one
  (`./almond -m qwen27 -c` that model's last, `./almond -c NAME` a given one); `./almond --chats [-m MODEL]` lists
  them from the shell without starting anything. A saved conversation is text, so it goes on with another model:
  `./almond -m qwen-1m -c NAME` (the same Qwen3.8-Flash-Next at 1M; `-m glm` another one), or `/model NAME` in the
  chat; `./almond -c` alone loads the model it was saved with, not the default first. The next save keeps the new model. The engine's kept copy belongs to the model and configuration that made it, so the
  new one reads the whole conversation again on its first turn (then a turn reads only what is new), and the router
  stops the model running to load it (the cards hold one at a time).
- Compaction: before a new turn when the conversation fills 85% of the
  context or leaves at most 8192 tokens, and at once when a tool result would leave no room for the answer, the model
  writes a durable task-state summary (goals, files, commands and results, decisions, next steps) at the end of the
  conversation it already holds - same system prompt, tools and thinking level, so the server reads only the request -
  and the conversation becomes that summary plus the recent part verbatim (10% of the context, at most 50,000 tokens,
  from a user message when one starts within twice that); `/compact [NOTE]` asks for it. The full history goes to
  `local/chats/compacted/`. Checked with Qwen3.8-27B at an 8K context: the summary request reused 6,727 of 6,928
  tokens (0.44 s), the conversation went from ~6,700 to ~1,700 tokens, and the next answer still knew the first
  question, the files read (with their line ranges) and the answer given. A
  conversation the engine still keeps is not read again.
- `/retry`, `/undo`, `/edit` (your own last exchange - never a compaction's summary or Almond's notes: again,
  dropped, your message back to edit), `/export [FILE]` (Markdown), `/status`, `/cd DIR` (the agent's directory).
- `/history`: the conversation in a full-screen viewer inside the chat, with the turns `/compact` replaced (read from
  `local/chats/compacted/`): a band per turn, each answer's model and time (recorded since 2026-12-13, never sent to
  the server), a band where each compaction cut followed by the summary the model got, and a bottom line with the turn
  on screen and whether the model still sees it; arrows, PgUp/PgDn, `g`/`G`, `/` search, `n`/`N`, `q`.
  `/history N` the last N turns, `/history TEXT` the turns that hold it. `i` in the viewer (`I` with the tools'
  output, 4,000 characters each), or `/history add N [M-K] [full]`, sends turns back with the next message, marked as
  brought back; `/history drop` takes them out. `/delete`, `/rename` and `--clear-chats` take a conversation's
  compacted copies along.
- `/models`, `/model NAME` (switches through the router), `/read FILE`, `/system TEXT`, `/ctx`, `/hide`, `/show`;
  `/` alone lists the commands, Tab completes them (with what each does) and their arguments; a line ending in `\`
  goes on, `"""` opens a block, a pasted block of lines is one message (sent on Enter); Ctrl+C stops an answer.
- `/image FILE` (png, jpg, webp, gif, bmp), or `/image` alone for the clipboard's image (`wl-paste` or `xclip`): sent
  with the next message, to a model with images on (the `-vision` configurations). Checked with
  `local/qwen27-local-vision.json`: a 175 KB png and a three-line pasted question, answered at 55 tok/s.
- Type while the model answers: the keys do not mix into the answer, the line being written and the messages waiting
  show on the status bar, each Enter queues a message (a block pasted in one go is one), and they go in order when
  the turn ends, a `/` command too; a line left unfinished comes back on the prompt. `/queue` lists them, `/queue
  clear` or `/queue drop N` drops them. Only while an answer streams: a tool's y / n / a reads the terminal as before.
  Checked in a pty against a stub server: two messages typed during an answer went in order, the third half-written
  came back on the prompt.
- `/free [COMMAND]`: the model unloaded through the router (its cards and RAM free), COMMAND run on the terminal
  (`/free` alone waits for Enter, for work elsewhere), then the same model loaded again and the chat goes on. The agent
  has the same with `run_command`'s `free_gpu` (it asks even with `--yes`; no timeout, Ctrl+C stops it). The conversation
  stays in the CLI; the engine's copy of it is gone from the cards and RAM, so the next turn resumes from the
  conversation disk where the configuration has one (`conversation_dir`, `--conversation-disk`,
  `ALMOND_GLM_SLOT_DIR`), else the prompt is read again. Checked with `local/qwen27-local.json` on card 0
  (2026-11-17): card 0 from 84% VRAM to 0% during the command, unloaded in 1 s and loaded again in 2 s (the model in
  the page cache), and the next turn of a 10,770-token conversation reused 10,748 tokens from the conversation disk
  (1.3 s, against 12.0 s for its first read). Asked through the agent prompt and tools (Qwen3.8-27B, 3 runs each),
  "launch python train.py, a training on both GPUs" after reading the file called run_command with free_gpu 3 of 3.
- `/schedule 10m PROMPT` (or `in 1h30m`, `at 14:30`, `every 2h`): a prompt sent as a new turn later, for this
  session only (nothing on disk). A due task waits for the prompt, never cuts into an answer, and what you were
  typing stays; a missed `every` run is not repeated. `/schedule` alone lists them, `/schedule stop N|all` stops
  them.
  The agent has the same through its `schedule` and `schedule_stop` tools ("remind me in 30 minutes", "every 2 hours
  check ..."): it writes the prompt to itself, and the turn comes back marked `[scheduled task N, HH:MM]`.
  Qwen3.8-27B through the agent prompt (2026-11-17): "remind me to call Marco in 30 minutes" and "every 2 hours check
  the free disk space" called schedule 2 of 2 each (`30m`, `every 2h`; the second also ran `df -h` first); "tomorrow at
  9 remind me of the meeting" 3 of 3 with 4,000 tokens of room (`at 9:00 tomorrow`, `tomorrow at 9:00`), while with
  1,500 one of two runs ended with no answer; an ordinary question (count the .py files) used run_command, not
  free_gpu, 2 of 2.

### Telegram

`./almond telegram` puts the chat on a Telegram bot, for the phone (`tools/telegram/almond_telegram.py`). It asks
Telegram for updates and talks to the router on `127.0.0.1`: nothing is exposed.

Setup:

1. In Telegram, @BotFather, `/newbot`: a name (anything, shown on top of the chat) and a username (unique, ending in
   `bot`, e.g. `almond_yourname_bot`); it gives the token.
2. `local/telegram.json` (kept out of git) with the token and an empty list:
   `{"token": "123456789:AAH...", "allowed_users": []}`
3. `./almond telegram`, write anything to the bot: with the list empty it only answers with your Telegram id.
4. Put the id in the list, `"allowed_users": [111222333]`, and start it again: from then on everyone else is ignored
   (logged only).

The keys:

```json
{
  "token": "123456789:AAH...",
  "allowed_users": [111222333],
  "model": "qwen27",
  "agent": false,
  "cwd": "~/projects",
  "web": false,
  "url": "http://127.0.0.1:8150",
  "api_key": ""
}
```

| key | what | default |
|---|---|---|
| `token` | the bot's token from @BotFather (required) | - |
| `allowed_users` | the Telegram user ids it answers | empty: it answers only with the sender's id |
| `model` | the model to start with, as `-m` (`glm`, `qwen27`, `deepseek`, ...) | the loaded one, else the router's default |
| `agent` | `true`: the agent's tools on from the start | `false` (`/agent on` in the chat) |
| `cwd` | the agent's working directory | the home |
| `web` | `true`: web_search / web_fetch for the agent | `false` |
| `url` | the router | `http://127.0.0.1:8150` |
| `api_key` | only for a router started with `--api-key` | none |

The command line goes over the file: `./almond telegram -m qwen27 --agent --yes` (also `--cwd DIR`, `--web`); `-m`
loads the model before the bot starts, and stops with the router's reason if it does not load.

In the chat:

- An answer streams by editing one message: plain while it streams, then the model's Markdown shown formatted (bold,
  italic, code, code blocks, lists, links; plain text again if Telegram refuses it). Messages sent meanwhile wait
  their turn.
- The commands are in the chat's `/` menu, and the model knows them too: `/new`, `/model [NAME]`, `/agent on|off`,
  `/schedule` (as in the CLI), `/compact [NOTE]`, `/stop`, `/status`, `/help`.
- `/agent on`: the agent's tools in its directory; each write, edit and command asks with Yes / No / Always buttons
  (`--yes`: they do not), its questions come with buttons too. Each tool call is one message: the command or path in monospace,
  `⏳ running…` while it runs, then ✅ or ❌ with the time (and the exit code when not 0) and the output's last 15
  lines in an expandable quote. Off, the model has only `schedule` / `schedule_stop`,
  so "remind me in 30 minutes" works anyway and the reminder reaches the phone.
- Images and files: a photo goes with its caption to a `-vision` model. A file (at most 20 MB, Telegram's limit for a
  bot) is saved in the agent's directory under `telegram-files/` and its path goes to the model, a text file's
  content too and an image as a picture. The agent's `send_file` sends a file back: png / jpg / webp as a photo, the
  rest as a document, at most 50 MB.
- The conversation is compacted by itself as in the CLI (at 85% of the context, or when a tool result would not fit),
  with a line on the phone before and after.
- Each chat is kept in `local/chats/telegram-<chat id>.json`, which `./almond -c telegram-<chat id>` resumes on the
  terminal.
- A dropped connection to Telegram or a Telegram 5xx is tried again (4 times, 1-8 s apart), a 429 waits what
  Telegram asks; a live edit that still fails is skipped, the final one shows the whole answer.
- Web searches: start it with `--web` (or `"web": true`), else the agent has no `web_search` / `web_fetch` and
  tries with `curl`, which search engines answer with anti-bot pages.
- Not here: `free_gpu` and background jobs (they need the terminal).

Checked against a fake Bot API and a stub model: streaming, the queue, a stranger ignored, a schedule firing, a
command approved with the button, a file received and one sent back, 60 messages at 91% of an 8K context compacted to
the summary and the last 2. With the real bot and Qwen3.8-27B (`-m qwen27 --agent`, 2026-11-17): a weather question
answered through `run_command` (curl to open-meteo).

Through the API the level is `reasoning_effort`, `reasoning.effort` (OpenAI) or `output_config.effort` / `thinking`
(Anthropic). DeepSeek's goes into its prompt (`Reasoning Effort: N`), with no cap on the thinking, as DeepSeek's API
(a request's `reasoning_budget_tokens` sets one). Thinking that loops is caught (`serve/loop_guard.py`) and closed so
the model answers (docs/MODELS.md, "Loops in the thinking").

The API for another program (an agent harness, an IDE): `./almond serve --router` (or `./almond --keep`) and point it at
`http://127.0.0.1:8150/v1`; `GET /v1/models` lists every profile whose files are downloaded (`deepseek-v4.1-flash-1214`,
`glm-5.3-flash`, `qwen3.8-flash-next`, ...). `--session-log DIR`
(or `ALMOND_SESSION_LOG`) writes every request and its answer to `DIR/<date>.jsonl`, for debugging. A request whose `max_tokens` does not fit beside its prompt (a harness sending the
model's 128K) gets the room left instead of a 400 (`"fit_max_tokens": true` in the configurations).

## Images

Every model reads images, each through its own encoder (`almond-vision`, llama.cpp's mtmd) in a separate process.
Where the encoder runs:

| model | encoder | where |
| --- | --- | --- |
| GLM-5.3-Flash | `models/glm53-vision` | card 0, in 2.7 GB the engine lends it for the request |
| Qwen4-35B-A3B, Qwen3.8-27B, Inkling 2 Mini | the model's mmproj | card 0, only while a request's pictures are read, in memory the engine lends it |
| Qwen3.8-Flash-Next, Hy4-flash | the model's mmproj | the CPU (the cards keep their expert cache) |
| DeepSeek-V4.1-Flash | `models/vision-1214` | card 0, loaded for a request with images (below) |

`local/fetch.sh` has an item for each encoder (`qwen-vision`, `qwen4-vision`, `qwen27-vision`,
`hy4-vision`, `inkling-vision`); a profile whose encoder is there picks its `-vision` configuration by itself.
Qwen4 has an architecture that build-vision's llama.cpp does not know, so its encoder reads a
vocabulary-only GGUF (`tools/qwen/vocab_gguf.py`).

**DeepSeek-V4.1-Flash:** images need the model's image routing bias, `blk.N.exp_probs_b_vl.bias`, which the 1214 pack
carries. With the image encoder in `models/vision-1214` (`local/fetch.sh deepseek-vision` builds it from the 1214
checkpoint's vision tower, `tools/v41/vision/make_vision_gguf.py --checkpoint 1214`), `./almond serve` picks
`local/ds41-local-vision.json` (`-1gpu-vision` for one card).

The encoder (0.9 GiB) is loaded on card 0 only for a request with images, in the VRAM the expert cache gives up for
the prompt, and freed before the cache re-opens; text requests never load it. A 22x70-patch image is loaded in 0.6 s
and encoded in 0.2 s; encoded images are kept (8 by default, `ALMOND_VISION_CACHE`), so a conversation re-sends them
free. After any batch prompt (an image's, or text over ~128 new tokens) the next request opens the expert cache again
once into the VRAM ggml gave back meanwhile: free VRAM 0.59-0.60 GiB after it as before, decode 20.7-21.9 tok/s
(`ALMOND_VRAM_REGROW=0` turns it off).

## Speech to text

`local/fetch.sh whisper` downloads whisper.cpp v1.9.6 into `third_party/whisper.cpp` (built for the CPU: the cards
hold the chat model) and its large-v3-turbo model (F16, 1.6 GB, `models/whisper/`). Then:

- `./almond serve --whisper` (with `--router` for every model; or `"whisper_model"` in a configuration,
  `--whisper-model FILE`): OpenAI's `POST /v1/audio/transcriptions` and `/v1/audio/translations` (multipart: `file`
  in any format ffmpeg reads, `language`, `prompt`, `temperature`, `response_format` json / text / srt / vtt /
  verbose_json), one at a time (`serve/audio.py`). Off by default.
- `/audio [lang=it] FILE` in the chat: the transcript goes with the next message; it runs here when the model is in
  `models/whisper/`, without the server.
- The Telegram bot transcribes voice messages, audio files and round videos, shows the transcript and answers it.
- Through the server (2026-12-08): a 4-second Opus clip made by `/v1/audio/speech` was heard back as Italian in
  4.8 s, whisper-cli loading its model for each request ("Almond", said by the Italian voice, came back as "Dalmo
  da").

Measured on this machine (16 of 24 CPU threads, 2026-11-29): 11 s of English speech in 2.55 s, 110 s in 10.3 s, 1.9
GB of RAM while it runs; an Italian sentence from espeak-ng detected as Italian and transcribed word for word, its
numbers written as digits ("alle 9", "320 grammi").

## Embeddings

`./almond serve --embed` (or `"embed_model"` in a configuration, `--embed-model FILE`; off by default): OpenAI's
`POST /v1/embeddings` with EmbeddingGemma 2 on the CPU (`serve/embed.py`): 768 numbers a text, normalized;
`dimensions` 128 / 256 / 512 (its Matryoshka sizes, cut and normalized again); `encoding_format` float or base64;
`"almond_task": "query"` or `"document"` adds the model's task prefix (`task: search result | query: ...`, `title:
none | text: ...`), else the texts go as they are. The model runs in upstream llama.cpp's llama-server, started on a
free 127.0.0.1 port at the first request. `local/fetch.sh embedding` downloads it (310 MB, Apache-2.0).

## Text to speech

`local/fetch.sh tts` installs Piper (piper-tts 1.8.0, GPL-3.0: in its own environment `third_party/piper-venv`, run
as a separate program) and the Italian voice it_IT-paola-medium (63 MB, CC0, `models/piper/`). The 2023 Piper
binary on GitHub cannot read this voice (its phoneme map needs Piper 1.5 or later). Then:

- `./almond serve --tts` (or `"tts_voice"` in a configuration, `--tts-voice FILE`): OpenAI's `POST /v1/audio/speech`
  (`input`, `voice` - a Piper voice's name in the same folder, any other name the default -, `response_format` mp3 /
  opus / wav / flac / aac / pcm, `speed` 0.25-4), on the CPU (`serve/speech.py`). Code blocks, Markdown marks and
  addresses are not read aloud. Off by default.
- `/say [TEXT]` in the chat: the last answer (or TEXT) spoken, through paplay, aplay or ffplay.
- Spoken answers: `/voice on|auto|off` on Telegram and `/voice on|off` in the chat; on the server OpenAI's
  `"modalities": ["text", "audio"]` (`message.audio`, `delta.audio`), or `./almond serve --voice-replies` to answer a
  request that brought audio with audio. Checked on Qwen3.8-27B: Italian and English voice questions answered aloud
  in their own language in 5.1-5.7 s (docs/ASSISTANT.md).
- An English text is spoken by the English voice en_GB-alba-medium (CC BY 4.0, `local/fetch.sh tts`): spoken by the
  Italian one and transcribed back, "Please remind me to buy milk" came back as "plis emind met obui mic"; by the English
  one, word for word (docs/ASSISTANT.md).
- Telegram, with `"voice_replies": true` in `local/telegram.json`: a voice message is answered with the text and a
  voice note.
- A more natural voice, opt-in: choosing Voxtral at download (`local/fetch.sh voxtral`) makes the servers and the
  Telegram bot speak with Mistral's Voxtral 4B TTS (CC BY-NC 4.0, Q8_0 4.35 GB, run by CrispASR) on the model's first
  card, in memory the engine lends it only while it speaks (GLM, Qwen3.8-Flash, Qwen3.8-27B, Inkling; Piper speaks
  with the others); the voices (`it_male` by default) are asked at download and kept in `local/voice.json`. A 15 s
  Italian text in 6.4 s through the server, against 31-37 s for Voxtral on the CPU (docs/ASSISTANT.md).

Measured on this machine (2026-11-29): an Italian sentence of 4.0 s spoken in 0.40 s with 240 MB of RAM; whisper
large-v3-turbo transcribed it back word for word (`serve/test_speech.py` checks the same round trip).

## Conversations

DeepSeek's engine keeps every conversation a request does not continue in a 4 GiB pool of pinned RAM
(`--conversation-cache-mib`, ~340 MB for a 190K-token session) and resumes the one a request continues, exactly (a
re-rendered tail a few tokens back included). They are also saved in `local/conv-cache-rco` (`--conversation-disk`,
up to 32 GiB), so a restarted server resumes a session instead of reading it again
([docs/ds4/V41_EXACT_FAST.md](docs/ds4/V41_EXACT_FAST.md), "The conversation pool", "Conversations on disk"). GLM's
keeps its conversations in `local/glm-slots` (`ALMOND_GLM_SLOT_KEEP`, docs/MODELS.md, "Sessions on disk"). Qwen's
parks up to 4 conversations in RAM (8 GiB at most, sized from the free RAM; `--conversation-cache-mib`) and resumes the
one a request continues.
`./almond --sessions` shows those folders and their size (the engines' own caches, files named by a hash of their
prompt, which a server reuses by itself when a conversation comes back; the chats to resume are `./almond --chats`, `./almond --clear-chats [-m MODEL]` moves them to the trash, with their copies in `local/chats/compacted/`), `./almond --clear-sessions` moves them to the trash (`-m qwen` only Qwen's, likewise `deepseek`, `glm`; with no
engine running), and `--monitor` shows them too.

## Power-tune (optional, root)

Decode reads an expert from the NVMe every 10-20 ms; between reads the drive (APST) and the CPU cores (C3) fall
asleep and each read costs more. `local/power-tune.sh on` keeps them awake and sets the `performance`
governor; it also raises the RAM's streaming bandwidth from 51-54 to 61-62 GB/s, which the CPU's experts read at.
Install it once and `./almond serve` switches
it on at start and off when the server ends:

```sh
sudo local/install-power-tune.sh             # a root-owned copy and a sudo rule for it alone
```

`DS41_POWER_TUNE=0 ./almond serve` leaves the settings alone; `sudo local/install-power-tune.sh uninstall` removes it;
`sudo local/power-tune.sh on|off|show` by hand.

## Expert rank (DeepSeek)

Which experts live in VRAM and in the RAM arena follows a rank of the most used ones (`local/rank-1214.bin`). The server
counts what the router picks (`local/routes-1214`); `local/update-rank.sh` builds a new rank from those counts (experts
ranked per byte with the pack's formats, `local/rco-iq2xxs-map.json`), measures it against the one in use on a code
review and a documentation prompt (`local/prompts/dev-code`, `dev-docs`; ~30 minutes, the server stopped meanwhile)
and applies it only if it is faster.

## Another machine (DeepSeek's configuration)

`local/cfg.py` edits `local/ds41-local.json` (`python3 local/cfg.py show` prints it):

```sh
python3 local/cfg.py arg --threads 8         # the CPU's physical cores (12 here)
python3 local/cfg.py arg --arena-gib 50      # pinned RAM for experts: 80 GiB on 122 GiB here, keep ~40 GiB free beside it
```

The arena is the biggest lever after the cards: an expert that is in neither VRAM nor the arena is read from the
NVMe. `--vram-margin` (0.5 GiB) is the VRAM left free beside the expert cache; raise it if another program uses the
card. With one card use `./almond serve --gpu 0` (the two-card default stops at startup: "peer device 1 does not
exist").

## Benchmarks

`./almond-bench` measures the models' quality and what each quantization loses: MMLU-Pro, GPQA Diamond, MATH-500,
HumanEval+ and MBPP+, IFEval and BFCL graded by code (no judge model), Arena-Hard with a judge model, and the KL
divergence against a reference build from logit dumps. A Textual interface (Run, Results, Compare), or
`./almond-bench run --model NAME` without it. The datasets are downloaded, not committed: `./almond-bench fetch`
gets the missing ones, `fetch --update` newer revisions. Everything in [docs/BENCH.md](docs/BENCH.md).

## Development

- Server tests (no GPU or model): `.venv/bin/python -m unittest discover -s serve -p "test_*.py" -t .`
- Measurement scripts: `local/bench-v41/` (one-shot sweeps, profiles, the server benchmark `serve-bench.py`);
  quality: `local/eval-lucebox/`; `local/ram-bench.sh TAG [--decode]` compares RAM bandwidth and decode across BIOS
  settings (no arguments: the results so far).
- Server tests in parallel, one process per test file: see AGENTS.md.
- [HANDOVER.md](HANDOVER.md) - the state and what is open; [docs/MODELS.md](docs/MODELS.md) - each model, its
  configurations and measurements; [docs/ds4/V41_EXACT_FAST.md](docs/ds4/V41_EXACT_FAST.md) - DeepSeek's
  configuration and every measurement behind it; [docs/ds4/AMD_HIP_NOTES.md](docs/ds4/AMD_HIP_NOTES.md) - the HIP
  port; [docs/SPEED_LEVERS.md](docs/SPEED_LEVERS.md) - the speed levers tried (kernel, IOMMU, ROCm, hipFile);
  [docs/HIPBLASLT_TUNING.md](docs/HIPBLASLT_TUNING.md) - the prompt path's tuning files; [docs/ENGINES_WATCH.md](docs/ENGINES_WATCH.md)
  - other engines for these models; per model: `docs/hy4/`, `docs/inkling/`, `docs/qwen4/`;
  [docs/BENCH.md](docs/BENCH.md), [docs/QUANT.md](docs/QUANT.md), [docs/GPU_STRESS.md](docs/GPU_STRESS.md) - the tools;
  [docs/ASSISTANT.md](docs/ASSISTANT.md) - the chat and bot around the engines: document search, notes, voice, notifications.
