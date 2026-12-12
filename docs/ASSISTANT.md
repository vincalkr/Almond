# The assistant around the engines

What the chat (`./almond`), the Telegram bot (`./almond telegram`) and the server (`./almond serve`) do beside running a
model: the agent's optional tools, the document search, the agent's notes, voice in and out, notifications, and the
server's extra endpoints. Everything here is off until a flag or a configuration key turns it on, runs on the CPU (the
cards stay with the model) and keeps its data on this machine.

## Installing it

On a new machine `./setup.sh` lists them with the models, or `./local/fetch.sh whisper tts embedding` directly:

| Item | What it downloads and builds | Size |
| --- | --- | ---: |
| `whisper` | whisper.cpp v1.9.6 cloned into `third_party/whisper.cpp` and built for the CPU; `ggml-large-v3-turbo.bin` | 1.6 GB |
| `tts` | piper-tts 1.8.0 in its own environment `third_party/piper-venv` (GPL-3.0, run as a separate program); the voices it_IT-paola-medium (CC0) and en_GB-alba-medium (CC BY 4.0) | 0.3 GB |
| `embedding` | `embeddinggemma-2-Q8_0.gguf` and its picture/sound encoder `mmproj-embeddinggemma-2-Q8_0.gguf` (Apache-2.0); its server is upstream llama.cpp's llama-server, which `./build.sh` builds in `build-inkling/llama.cpp` once this file is there (fetch says so when it is missing) | 0.9 GB |

Checked on a clean worktree of this repository (2026-12-08): `./local/fetch.sh whisper tts embedding` cloned and built
whisper.cpp and made the Piper environment in 34 s (the model files already there), both worked at once, and it named
the missing llama-server.

## Where things are kept

| What | Where | Kept | How to see it | How to delete it |
| --- | --- | --- | --- | --- |
| The document search: passages and their vectors | `local/doc-index.sqlite` | between sessions, until removed | `/index` (folders), `/index files [DIR]`, `/search QUESTION` | `/index forget FILE` (one file), `/index drop DIR` (a folder), or delete the file |
| Files sent to the bot | `telegram-files/` in the bot's working directory | until deleted | the folder | the folder |
| The agent's notes (its `memory` tool) | `local/agent-memory/<working directory>.md` | between sessions | `/memory` | `/memory rm N`, `/memory clear` |
| Saved conversations | `local/chats/` | until deleted | `/sessions`, `./almond --chats` | `/delete N` |
| Batches (server) | the `--batch-dir` folder | until deleted | `GET /v1/batches`, `/v1/files` | `DELETE /v1/files/ID` |

None of it is inside the engine: the engine holds only the conversation being answered (and its conversation cache).
The document search and the notes are files the chat and the bot read; the model sees a passage only when it calls
`search_docs` or `memory` and the result comes back into the conversation. `/index forget` and `/index drop` remove
passages from the search, never the documents themselves; a file still inside an indexed folder comes back at that
folder's next indexing.

## The agent's optional tools

`./almond --agent --tools NAMES` (or `all`; `/tools` in the chat; `"tools"` in `local/telegram.json` for the bot), off
by default so the tool list and the engine's conversation cache stay as they were (`tools/cli/agent_extra.py`):
`grep`, `glob`, `edit_files` (several edits written together or not at all), `git` (read-only), `view_image`, `memory`,
`python` (an interpreter that keeps its variables), `subagent` (a task done in a conversation of its own; only its last
answer comes back), `search_docs`, `symbols` (a file's outline, where a name is defined, the lines that use it: Python
through `ast`, C/C++/HIP, JS/TS, Go, Rust and shell through patterns, no language server), `apply_patch` (a unified
diff over one or more files, written all of it or nothing; each hunk placed near its line number, then ignoring
whitespace; `--- /dev/null` creates a file, `+++ /dev/null` deletes one, `/revert` puts them back) and
`read_document` (PDF through pdftotext, Word, Excel, PowerPoint, OpenDocument and EPUB read from their XML, by pages,
sheets or slides; no new dependency). Checked on 2026-12-08: `symbols outline` over `src/` (5,400 definitions) in
about 1.5 s, with no call or `if constexpr` taken for a definition among the most frequent names; the tests in
`tools/cli/test_agent_extra.py`. `--agents-md` puts AGENTS.md / CLAUDE.md from the repository's root down to the
working directory in the system prompt; `--mcp-config FILE` adds MCP servers' tools; `/revert` puts back the files the
agent changed in the last turn. The README lists what each was checked with.

## The document search

`/index DIR` reads a folder's text files and PDFs (pdftotext), cuts them into passages of about 1,500 characters and
stores each with a vector from EmbeddingGemma 2 (`local/fetch.sh embedding`, 310 MB; `serve/embed.py` runs it in
upstream llama.cpp's llama-server on the CPU, started at the first use). A query is turned into a vector the same way
and the nearest passages come back, so a question finds a passage that says the same thing in other words or another
language. Without the model the search is by words (BM25, SQLite's FTS5). Indexing a folder again reads only the files
that changed. The agent searches with `search_docs`; `/search QUESTION` shows what it would get: the similarity (cosine,
1 = the same meaning), the file, the line and the start of each passage, and the time the search took.

On the screen, each `search_docs` call shows the same list under the tool's line:

```
  ⚙ search_docs quando devo far controllare il riscaldamento?
    by meaning (EmbeddingGemma 2), 2 passages in 73 ms:
     1. 0.76  /home/.../casa.md:1  La caldaia va revisionata ogni due anni; ultima revisione marzo 2025.
     2. 0.67  /home/.../contratto.txt:1  Art. 7 - Recesso. Il conduttore può recedere dando avviso sei mesi...
```

How well it finds: `tools/cli/eval_docsearch.py` asks 28 Italian questions over `docs/` (mostly English), each tied to a
phrase of the passage that answers it (`local/eval-docsearch/questions.json`). 2026-12-06, 20 files indexed in 82 s
with 16 threads: the answer in the first 5 passages for 17/28 by meaning and 7/28 by words, in the first 10 for 21 and
10. Merging the two (reciprocal rank fusion) gave the same 17 and 21 and one first place less, also on the 5 questions
that name a flag or a variable, so the search is by meaning alone. EmbeddingGemma 2 was chosen over
Qwen3-Embedding-0.6B on 25 of these questions (2026-12-01): 17/25 against 11/25 in the first 5, 7,900 against 3,600
characters a second, 10 against 29 ms a query.

On Telegram (`local/telegram.json`): `"index_sent_files": true` puts every file sent to the bot into the search (the bot
says so when it is in), `"index_dirs": ["~/Documenti"]` keeps folders in it (read again at the start and every
`"index_every_min"` minutes, 30, on a thread of their own). With either key the model has `search_docs` also with the
agent off and is told to search the user's documents first when a question may be about them; `/index`, `/search` and
`/memory` work in the bot as in the chat. Checked on Qwen3.8-27B with the agent off (2026-12-08): a rental contract
sent as a file was searchable 1 s later, and in a new conversation "con quanto preavviso posso lasciare
l'appartamento?" made the model search and answer from its article 7, naming the file - the contract says "recesso"
and "avviso", not "preavviso" or "lasciare".

### Pictures and recordings

With the embedding model's encoder (`models/embedding/mmproj-embeddinggemma-2-Q8_0.gguf`, 555 MB, part of `local/fetch.sh
embedding`) `/index` also reads pictures (png, jpg, gif, bmp; webp, heic, tiff, avif through ffmpeg) and recordings
(wav, mp3, flac; ogg, opus, m4a, aac, webm through ffmpeg, the first 5 minutes), each as one item whose vector comes
from what it shows or says, in the same space as the texts': a written question finds a photo or a voice note. The
search lists them as `[image] name` / `[audio] name`, and tells the agent to open a picture with `view_image`. On
Telegram, with `"index_sent_files": true`, photos and voice messages sent to the bot are kept in `telegram-files/` and
indexed too.

Checked on six items (2026-12-08: a receipt and a road sign drawn with text, a drawn landscape, two Italian voice
notes made by Piper, one as Opus in Ogg like Telegram's, a text file): "quanto ho speso al supermercato?", "quando va
controllato il riscaldamento?", "appuntamento con il proprietario", "una foto di montagne" each found its picture or
recording first (similarity 0.67-0.80); 0.1-0.3 s a picture or a short recording on the CPU. A text saying the same
thing as a picture ranks with it (a decoy text came first once, the picture second). Pictures drawn here and a
synthetic voice are a small check, not a measure on real photos.

## The agent's notes

The `memory` tool (`--tools memory`) keeps short notes per working directory in `local/agent-memory/`: the model reads
them at the start of a task and adds what took effort to find. `/memory` lists them, `/memory rm N` deletes one,
`/memory clear` all of them.

## Voice

In: whisper.cpp large-v3-turbo on the CPU (`local/fetch.sh whisper`). On Telegram a voice message, an audio file or a
round video is transcribed, the transcript shown (🎤 ...) and answered as a written message; `/audio FILE` in the chat;
`POST /v1/audio/transcriptions` and `/translations` with `./almond serve --whisper`. The language is detected.

Out: Piper (`local/fetch.sh tts`) with the Italian voice it_IT-paola-medium, and the English voice en_GB-alba-medium for
a text that is English: the server picks the voice of the text's language (`guess_language`, its most frequent short
words) unless the request names one; OpenAI's voice names ("alloy") count as none. With `"voice_replies": true` the bot
answers a voice message with the text and a voice note; `/say` in the chat; `POST /v1/audio/speech` with
`./almond serve --tts`. Code, Markdown marks and links are not read aloud.

So a voice message on Telegram is always answered in writing, and also spoken when `voice_replies` is on.

Spoken answers, wherever the question comes from:

- Telegram: `/voice auto` (a voice message gets a voice note back; `"voice_replies": true` starts each chat here),
  `/voice on` (every answer), `/voice off`.
- The chat: `/voice on` reads every answer aloud as it ends, in the background (paplay, aplay or ffplay); the next
  answer or `/voice off` stops it.
- The server: OpenAI's audio output on `/v1/chat/completions` - `"modalities": ["text", "audio"]` with `"audio":
  {"voice", "format"}` (mp3, opus, wav, flac, aac, pcm16) adds `message.audio` (`id`, base64 `data`, `expires_at`,
  `transcript`), or in a stream one chunk with `delta.audio` right before the one that finishes. `"almond_audio_reply":
  "auto"` (or `./almond serve --voice-replies`, `"audio_reply": "auto"` in the config) speaks the answer when the
  request itself brought audio, so a client that sends a voice question gets a voice answer without asking. The
  answer is spoken whole once written, in the voice of its language; units are said in words ("28-30°C" as "28-30
  gradi", "70%" as "70 per cento").

Checked on Qwen3.8-27B with `--voice-replies` (2026-12-08): an Italian voice question ("che tempo fa a Roma in
agosto?") got the text and a 7.4-second mp3 in 5.7 s, an English one ("what is the weather like in London in
November?") a 6.8-second one in the English voice in 5.1 s; whisper heard both answers back word for word, except
"°C" read as "gradici" before the units were said in words.

Audio sent to the server's chat API: an OpenAI audio part (`{"type": "input_audio", "input_audio": {"data": BASE64,
"format": "mp3"}}`) in a `/v1/chat/completions` message or a `/v1/responses` input item is transcribed and put in its
place as text (`[audio, transcribed (it, 3 s)]` and the words), so the model answers what was said. That needs the
server's speech to text (`--whisper`); without it such a request is a 400 that says so. Until 2026-12-08 the chat
route dropped an audio part without a word and the model never knew there had been one. Checked on Qwen3.8-27B: a
3-second Italian mp3 with "Che cosa devo comprare e quando?" answered "pane, 320 grammi di prosciutto, domani alle
9:00" in 5.7 s (the transcription included); the same through `/v1/responses` in 4.6 s.

Measured (2026-12-08, 16 CPU threads, five Italian sentences spoken by Piper and transcribed back):

| | time for a 2-4 s clip | text |
| --- | ---: | --- |
| whisper-cli, the model loaded for each request (what runs) | 4.1-4.2 s | numbers right ("alle 9", "320 grammi"); English names wrong ("Realmond", "Quened App 6") |
| whisper-server, the model kept loaded | 3.8 s | the same mistakes |
| the audio context cut to the clip's length (`-ac`) | 2.5-3.7 s | worse: sentences repeated 2-4 times, words changed - not used |
| a vocabulary prompt (`ALMOND_WHISPER_PROMPT`, `"whisper_prompt"`) | 3.8-3.9 s | "Qwen" right in one sentence, nothing worse; opt-in |
| English names respelled for the Italian voice ("Kuèn", "Dìpsik") | - | not recognized either - not used |

The time is whisper's 30-second window, computed whole for a short clip, not the loading: keeping the model loaded
saved 0.35 s for 1.9 GB of RAM held, so it is not done. The names are lost on the speaking side: the Italian voice
says English words with Italian sounds, which no recognizer turns back into "DeepSeek". A human voice saying them is
the test that matters; these numbers are Piper's voice against whisper.

### Voxtral: a more natural voice on the card (opt-in)

Choosing Voxtral at download (`local/fetch.sh voxtral`, or its number in `./setup.sh`; it fetches Piper too) makes
every server, the router's children and the Telegram bot speak with Mistral's Voxtral 4B TTS (CC BY-NC 4.0,
non-commercial; the Q8_0 GGUF, 4.35 GB, run by CrispASR's `crispasr`) instead of Piper. The download asks for the
Italian and English voices (`it_male` and `neutral_male` when left empty) and writes them in `local/voice.json`
(`{"engine": "voxtral", "voices": {"it": ..., "en": ...}}`, read by `tools/cli/launch.py`); deleting the file goes
back to Piper. `./almond serve --voxtral` turns it on for one server without the file.

Voxtral runs on the model's first card in memory the engine lends it, as the on-demand image encoder does: the speech
takes its turn in the server's FIFO, the engine frees the tail of its weights (`VLEND`), crispasr speaks and ends, the
engine reads its weights back (`VRECLAIM`). The server tells the engine at load to be able to lend 5.5 GB
(`VOXTRAL_NEED_MB`; Voxtral took 5.1 GB at most). The engines that lend are GLM, Qwen3.8-Flash, Qwen3.8-27B and
Inkling; with DeepSeek or Hy4, a model on two cards, a refused lend or a Voxtral failure, Piper speaks. The voice
follows the text's language; a request can name any of Voxtral's 20 voices, or a Piper voice as `piper:NAME`. The
Telegram bot and the chat's `/voice` ask the server for the voice when Voxtral is chosen, and speak with Piper on the
CPU when the server cannot.

Five voices compared on the same Italian text of 12-17 s (2026-12-12; 12 CPU threads, an RX 7900 XTX with no model
loaded; the time is the whole command with the model file in the page cache):

| | size | where | time |
| --- | ---: | --- | ---: |
| Piper it_IT-paola-medium | 63 MB | CPU | 0.7 s |
| Voxtral 4B Q8_0 | 4.35 GB | card | 3.4-4.8 s |
| Voxtral 4B Q8_0 | 4.35 GB | CPU | 31-37 s |
| Magpie 357M Q8_0 (NVIDIA Open Model License) | 0.62 GB | CPU / card | 7.9 s / 2.9 s |
| Chatterbox Multilingual (MIT) | 3.3 GB | CPU / card | 31 s / 11 s warm, 60 s with its load |
| Sibilia-TTS (CSM-1B, Italian only) | 6.6 GB | CPU / card (bf16) | 110 s / 12 s warm, 22 s with its load |

Voxtral was the voice chosen by ear. Through the server with the lend, on Qwen3.8-27B IQ3_S (card 1, 192K, q8_0 KV,
2026-12-12): `/v1/audio/speech` for the 15.4 s Italian text above 9.7 s the first time, 6.4 s after (against 3.4-4.8 s
for Voxtral alone on a free card: the lend, Voxtral's load and the weights read back cost about 2 s); a chat answer of
two sentences with its audio 8.5 s in all; the next text request right after answered correctly in 1.7 s. Magpie on
the card was faster (3.0 s through the server the same way) with a less natural voice; Chatterbox and Sibilia start a
process too slow for a speech per request (PyTorch ROCm, models/tts-trial/REPORT.md). Only Voxtral is kept.

An English text spoken by each voice and transcribed back by whisper (2026-12-08, three sentences):

| | Italian voice | English voice |
| --- | --- | --- |
| "Please remind me to buy milk, eggs and two kilograms of flour." | "plis emind met obui mic eges ant tuo kilogramso of fluid" | the sentence word for word |
| "The meeting with the landlord is moved to Thursday at three in the afternoon." | "They met in week the landlord is moved to tools they had trained after now" | word for word ("at 3") |
| "The server now runs Qwen and DeepSeek on two graphics cards." | "Te server no runes when under that second to graphics cards" | word for word but "QN" for "Qwen" |

## Notifications

`ALMOND_NOTIFY=telegram,desktop` (either): a message to the bot's first allowed user or a desktop notification when
an agent's background job ends, when an agent's turn took `ALMOND_NOTIFY_AFTER` seconds or more (120), and when a
server batch ends (`tools/almond_notify.py`).

## The server's extra endpoints

`POST /tokenize`, `/detokenize`, `/apply-template` (no loaded model needed), `POST /v1/completions` (a raw prompt), the Batch API with `--batch-dir`, `/v1/audio/*` with `--whisper` / `--tts`,
`/v1/embeddings` with `--embed`. Checked on Qwen3.8-27B on 2026-12-08; the README gives each one's numbers.
