# The server, the router, the chat and the assistant

The reference for everything around the engines: the server's APIs, the router, the terminal chat and its agent,
Telegram, images, speech, embeddings and the conversation caches. The README has the short version.

## The server and the router

`./almond serve` starts the router by default (`--router` stays accepted), putting every model of `local/router.json` behind one address, as llama-server's
router mode does: `GET /v1/models` lists them with their status (loaded / loading / unloaded), context and thinking
levels (`reasoning_levels`, `reasoning_default`); `POST /models/load` / `/models/unload {"model": NAME}`; a request that
names another model loads it, stopping the one running once its requests are done (the cards hold one at a time:
GLM loaded in 32 s, DeepSeek in 38 s from the file cache). The others go to the loaded model; `--no-autoload` refuses
instead.
Use `-m` / `--model` (`ds41`, `glm`, `qwen`, `qwen27`, `hy4`, `glimmer`, `mistral`) or `--config FILE` to start a single
model's server (the README's table lists them). `src/glm` and `src/qwen` are MIT
(`src/glm/LICENSE`, `src/qwen/LICENSE`). `local/fetch.sh` downloads and prepares the files.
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

## The chat

`./almond` is the chat in the terminal (it starts the router when nothing answers, and stops it on leaving):

```sh
./almond -m glm                            # a conversation; /help lists the commands (./almond alone: the help)
./almond -m glm --think-level low -p "..." # one prompt, the answer on stdout (the thinking on stderr)
./almond --monitor                         # the server's state, refreshed every second (no web pages)
./almond --session-log                     # the servers it starts log every request and answer to local/session-log/<date>.jsonl
./almond --cwd DIR                         # the agent's working directory (default: the current one; /cd in the chat)
```

- `--agent` gives the model tools to read, write and edit files and run commands in the working directory (each
  write, edit and command asks first; `--auto-approve` does not, and also allows `/tmp` for temporary scripts such as
  Playwright checks while still protecting other paths outside the working directory; `--allow-tmp` enables `/tmp`
  without `--auto-approve`, and `/allow DIR` allows one trusted directory for the session), and `web_search` and `web_fetch` (each asks before it runs
  too; `--no-web` leaves them out; implementation in `tools/cli/web_tools.py`, stdlib-only). Search providers are
  configured in `local/web.json` (gitignored) or environment variables and tried in order with automatic fallback:
  `searxng` (`ALMOND_SEARXNG_URL`, JSON API on; private, no key), `tavily` (`TAVILY_API_KEY`), `exa` (`EXA_API_KEY`),
  `brave` (`BRAVE_API_KEY`), `serper` (`SERPER_API_KEY`), `kagi` (`KAGI_API_KEY`), then the free fallbacks
  `duckduckgo` (HTML) and `duckduckgo_lite`. `web_search` supports parallel `queries` (up to 6) fused with URL
  canonicalization and Reciprocal Rank Fusion (RRF), filters (`time_range`, `domains`, `exclude_domains`, `topic`,
  `lang`), and `fetch_top` (0-5) to read the top pages in parallel and extract BM25-lite passages with numbered
  citations. `web_fetch` decompresses gzip/deflate, converts HTML to Markdown with Readability-style boilerplate
  scoring, extracts metadata (title, author, date), rewrites GitHub blob URLs to raw, extracts PDFs via `pdftotext`,
  supports optional `query`-focused passage extraction, blocks private/loopback IPs (SSRF guard, including redirects),
  strips invisible Unicode characters, and caches results on disk (`~/.cache/almond/web/`, 15 min search / 1 h fetch;
  `refresh: true` bypasses it). Set `"jina_reader": true` (`ALMOND_JINA_READER=1` or `JINA_API_KEY`) to opt into
  Jina Reader as a fallback for sparse JS-rendered pages. Pages are given to the model as data, never as instructions.

  Optional `local/web.json` (environment variables override file values):

  ```json
  {
    "providers": ["searxng", "tavily", "exa", "brave", "serper", "kagi", "duckduckgo", "duckduckgo_lite"],
    "searxng_url": "http://127.0.0.1:8888",
    "tavily_api_key": "",
    "exa_api_key": "",
    "brave_api_key": "",
    "serper_api_key": "",
    "kagi_api_key": "",
    "jina_reader": false,
    "jina_api_key": "",
    "cache_enabled": true,
    "cache_dir": "~/.cache/almond/web",
    "search_ttl": 900,
    "fetch_ttl": 3600,
    "timeout": 20,
    "allow_private_fetch": false,
    "user_agent": ""
  }
  ```

  Corresponding env vars: `ALMOND_WEB_PROVIDERS` (comma-separated), `ALMOND_SEARXNG_URL`, `TAVILY_API_KEY`,
  `EXA_API_KEY`, `BRAVE_API_KEY`, `SERPER_API_KEY`, `KAGI_API_KEY`, `ALMOND_JINA_READER`, `JINA_API_KEY`,
  `ALMOND_WEB_CACHE`, `ALMOND_WEB_CACHE_DIR`, `ALMOND_WEB_SEARCH_TTL`, `ALMOND_WEB_FETCH_TTL`,
  `ALMOND_WEB_TIMEOUT`, `ALMOND_WEB_ALLOW_PRIVATE`, `ALMOND_WEB_UA`.
- `--gui-use`, or `/gui on` in the chat (both turn the agent on; `/gui off` takes the tools away and ends the
  screen sharing; `/status` says `gui use`), gives the model the screen, the mouse and the keyboard: `gui_screenshot`,
  `gui_click` (left / right / middle, double), `gui_drag`, `gui_type`, `gui_key` (`ctrl+l`, `alt+F4`, `Return`),
  `gui_scroll`, `gui_wait`. Each action asks y / n / a, even with `--auto-approve` ("a" allows every gui action for the
  session; plan mode refuses them) and answers with a new screenshot. It needs a model that reads images (the `-vision` configurations, Qwen,
  Inkling, Hy4); with another one the chat says so at the start. The screen and the input go through the desktop
  portals (RemoteDesktop with a ScreenCast source) in `tools/cli/gui_portal.py`, run under the system `python3`
  (PyGObject, GStreamer's `pipewiresrc`, Pillow): Wayland without root, uinput or xdotool. The first time the desktop
  asks which monitor to share and whether to allow control; "remember" keeps a token in
  `~/.local/state/almond/gui-restore-token` (delete it to choose again). One monitor; the screenshot is sent with its
  longest side at 1280 pixels (`ALMOND_GUI_MAX`) and the model's x, y are its pixels. Checked on GNOME 51 (2560x1440
  at 125%): the first start with the dialog 24 s, later starts 0.2 s, a screenshot 0.1 s; the pointer lands on the
  pixel asked for once the coordinates are the stream's buffer pixels (the portal's logical size put it at 0.8x).
  Approvals come on a desktop notification with Allow / Always / Deny (Always = "a": every computer-use action for
  the session); the terminal says it waits there, and a notification closed without a button (or a server without
  buttons) brings the question back to the terminal; `ALMOND_GUI_APPROVE=terminal` keeps the terminal. Why: an answer
  typed in the terminal brought the terminal over the app the model works in - in a Thunderbird run the next
  screenshot showed the terminal, and the model called `gui_focus` three times with clicks on other windows between.
  A click on a notification's button moved no window (the active window the same before and after, 2026-12-17), and
  the button came back in 2.0-3.8 s. The notification goes through D-Bus from `gui_portal.py`, not `notify-send`,
  which in a sandboxed shell said the server had no buttons while GNOME lists them.
  In the chat these calls have their own entry, `🖥 computer use · left click at 405,692` (`type "..."`, `press
  ctrl+l`, `list the windows`, `find "Salva" in "Dati"`...), not the tool's name and its JSON; the approval reads
  `computer use: ...` and its "a" allows every computer-use action for the session; `/status` and `/agent` say
  computer use. A turn that acted on the desktop (a click, typing, a key, a scroll, a drag, a `gui_act`; not
  screenshots, reads or waits) ends with a notification, whatever its length - the model often leaves another window
  in front of the chat: "Almond: computer use done (N actions, time)" with the answer's start, on `ALMOND_NOTIFY`'s
  channels or else the desktop's (`notify-send`); `ALMOND_GUI_NOTIFY=0` turns it off; the 120 s notice of a long
  turn is not sent twice. The chat does not bring itself back to the front when it ends: that is the step computer
  use gets wrong most on Wayland, and the window left in front is often what was asked for (the map, the image).
  Typing goes as keysyms (any Unicode character). With Qwen3.8-27B (`-p`, `--nothink`, `--auto-approve`, 2026-12-17)
  "click into the empty Text Editor window and type a line" took four calls (screenshot, click, type, screenshot), the
  line typed right with no other window touched. The tools join the agent's tool list, so turning them on or off
  changes the system turn and the engine reads the conversation again once. The system prompt gets a short paragraph
  (`AGENT_GUI_PROMPT`): start with a screenshot, check each one, prefer the keyboard, ask before sending, buying,
  deleting or passwords; when the target is not on the screen, stop and say so; click into the target again before
  typing when it is not focused. Those two rules came from a failed run (2026-12-17, `--auto-approve`): the Text
  Editor window it was told to use had been closed, and the model looked for it for two minutes - the overview,
  workspaces, typing into whatever had the focus, then `run_command` with wmctrl, xdotool and xwininfo. Answering
  y / n in a terminal moves the keyboard focus to that terminal, so the next `gui_type` would land there.
  Keys and scrolling checked the same day with Qwen3.8-27B (`--nothink`, gui actions approved, every other tool
  refused): one `gui_type` of 80 lines (631 characters) typed right, `ctrl+Home`, `gui_scroll` 10 steps down and
  `ctrl+End` each moved the view as asked (the last screenshot shows lines 61-80 with the cursor after line 80; the
  model said 55-80), six calls, no other window touched.
  A missing target, three runs with the stricter rule ("In the LibreOffice Calc window click B2 and type 42", no
  Calc open, every action refused so nothing moved): one stopped after the first screenshot and asked; two tried one
  thing first (`alt+Tab`; `run_command wmctrl`) and stopped to ask when it was refused. Before the rule the model
  searched for two minutes. So the rule is not enough alone: the y / n of each action is what keeps it in place, and
  since 2026-12-17 `--auto-approve` no longer covers the gui actions (a `run_command` try is still covered by it).
  Older screenshots can be taken out of the conversation: `ALMOND_GUI_KEEP=N` keeps the latest N, removing the
  older ones in blocks once N + `ALMOND_GUI_PRUNE_EVERY` (5) are in, so the engine reads the conversation again once
  every 5 screenshots rather than at every step. Off by default: with Qwen3.8-27B (2026-12-17, "call gui_wait 14
  times", one run each) a step with its screenshot added ~365 tokens (the server's image is small), a step took
  1.8-2.0 s, and each pruning step 6.6-10.0 s (the read again), for ~1,250 tokens saved; the model also lost count
  more (18 calls without pruning, 53 s, 10.1K tokens; 50 calls with N = 3, 182 s). Worth it only for long sessions
  near the context's end or models whose images cost more tokens.
  Where the model clicks, measured (2026-12-17): 8 synthetic 1280x720 screenshots, 32 labelled buttons, "click the
  button labelled X" with the gui_click tool, greedy, thinking off, a hit when the point is inside the button.
  | Model | asked for pixels | asked for a 0-1000 scale |
  |---|---|---|
  | Qwen3.8-27B | 16/32 (x often at 0.78 = 1000/1280 of the spot: it mixed the conventions) | 29/32 (no miss; 3 answers without a call) |
  | Qwen4-35B-A3B | 25/32 | 26/32 |
  | Qwen4-35B-A3B before the engine fix below | 21/32 | - |
  So the gui tools take x and y on a 0-1000 scale of the screenshot (Qwen-VL's grounding convention), mapped to the
  screen by the CLI; `ALMOND_GUI_COORDS=pixels` brings pixels back. Other models are not measured.
  The engine fix: Qwen4-35B (and Qwen3.8-Flash-Next, the same `src/qwen` engine) answered about the previous
  screenshot - three different 1280x720 pictures in turn, all three described as the first, 312 of 317 prompt
  tokens reused. The server keys each picture by 32 hex digits of its sha256 (`img_keys=`); the engine read them with
  `strtoull(.., 16)`, which overflowed to the same value for every picture, so a conversation state holding another
  screenshot of the same size matched. It now hashes each key whole (FNV-1a); the three pictures got their own
  answers, 0 tokens reused, and the same picture again still reuses 312. GLM, Qwen3.8-27B, Inkling, Hy4 and DeepSeek
  keep the key as a string and did not have it. In computer use every screenshot has the same size, so before the
  fix the model was often looking at an earlier screen - the Thunderbird run's clicks that changed nothing.
  Every vision model checked after the rebuild (both `build-hip-fused` and `build-qwen4`), three different 1280x720
  pictures then the first again, "list the first row's button labels", thinking off:
  | Model (engine) | three different pictures | the first again |
  |---|---|---|
  | Qwen4-35B (`src/qwen`, fixed) | each its own labels, 0 tokens reused | 312 of 317 reused |
  | Qwen3.8-Flash-Next (`src/qwen`, fixed) | each its own, 0 reused | 299 of 306 reused |
  | Qwen3.8-27B (`src/qwen35`) | each its own, 0 reused | 0 reused |
  | GLM-5.3-Flash (`src/glm`) | each its own, 0 reused | 1037 of 1038 reused |
  | Hy4-flash (`src/hy4`) | each its own, 17-18 reused (the text before the picture) | 18 reused |
  | DeepSeek-V4.1-Flash-1214 (`src/ds41`) | each its own, 0-2 reused | 0 reused |
  Inkling 2 Mini was not checked: its encoder (`local/fetch.sh inkling-vision`) is not downloaded here.
  Qwen3.8-Flash-Next's clicks on the 32 buttons: 24/32 asked for 0-1000; asked for pixels it still answered on the
  0-1000 scale (23/32 read so, 0/32 as pixels), and 8 times wrote x as [x, y] (the CLI takes that).
  The accessibility tree (AT-SPI, in the same helper, no portal session needed): `gui_windows` lists the open
  windows that expose accessibility (app, title, size, active; also those behind others or on other workspaces) and
  says that an app missing from it may still be open - Thunderbird (a snap, Gecko: no tree while the desktop's
  accessibility setting is off) was not listed while open, and Qwen4-35B took it for closed, then looked for it with
  `run_command` (wmctrl, ps, starting it again, which did not bring it forward); GNOME's own window list
  (`org.gnome.Shell.Introspect.GetWindows`) answers "not allowed".
  `gui_focus(app)` brings an app forward the way GNOME does: Super, its name in the overview's search, Enter - the
  open window comes to the front, an app not running is started (GNOME only; it asks like the other actions).
  Checked 2026-12-17: Chrome active, `gui_focus("editor di testo")`, Text Editor active (the tree's state and the
  screenshot). The prompt says to use it, once, instead of dock icons, the overview or `run_command`, and to stop and
  ask when the app is still not in front. Further: `gui_find` an element by its
  name or text (id, role, states, text, actions; `window` and `role` narrow it), `gui_read` a window's buttons, fields,
  labels and text as an outline with ids, `gui_act` an element's action (`click`, `toggle`...) or a text field's
  contents - through the tree, so in a window behind others and with no focus or coordinates; it asks y / n / a like
  the other actions. A window is picked by its exact title, then its app, then a title that starts with or contains
  the words; more than one match is an error that lists them. Measured on GNOME 51 (2026-12-17): 11 windows listed
  in 0.15 s, a window read in 0.03 s; Nautilus, Text Editor, Ptyxis, LACT, GitFourchette expose their elements,
  Chrome only its window (its own accessibility is off unless started with it) and Electron apps (VS Code, Claude,
  Docker Desktop) little. A text set with `gui_act` reached a Text Editor window behind the Claude app. No screen
  coordinates: on Wayland an element's extents are relative to its window, and GNOME's shell lists its windows'
  places unnamed - matching them by size failed (two windows of the same size; borders of 0 to +50 by toolkit), so
  a click from them could land on the wrong spot. The helper's GLib warnings go to
  `~/.local/state/almond/gui-portal.log`.
  Google Maps, "puoi navigare su google maps e trovare la posizione crotone, via peppino impastato, 87" (Qwen3.8-27B,
  thinking off, gui actions approved and commands refused): before the tree tools 12 actions and a refused
  `xdotool`, most of them to bring Chrome to the front (three clicks on its dock icon, the overview); with them
  `gui_windows`, a click, `ctrl+l`, the address typed with `/maps/search/...`, a wait - four actions, Chrome showing
  "Via Peppino Impastato, 87 - Google Maps". That click came before any screenshot (Chrome happened to be in front),
  so the prompt now says never to click or type before a screenshot has shown the spot. The model still tried (the
  next run's first click came before any screenshot), so the code refuses a click, drag, type, key or scroll until a
  screenshot was taken, before asking for approval.
  The pointer with fractional scaling (GNOME 51, 2560x1440 at 125%, measured 2026-12-17): an absolute move is placed
  in the frame's pixels but refused past the stream's logical size (2048x1152) with "Invalid position" - the right
  512 and bottom 288 pixels, the dock among them, could not be clicked (the first checks had only tried the middle
  of the screen); a relative move goes in logical pixels (200 moved the pointer 248 x 244 frame pixels) with no such
  limit. `gui_portal.py` now moves absolutely to the nearest allowed point and relatively for the rest, the ratio
  taken from the portal's logical size and the latest frame's size (no fixed factor: at 100% they are equal and only
  the absolute move is used); the dock's Chrome icon and the top-right corner were reached, and the Maps run's dock
  click, which had failed, worked.
  The scale changed while gui use is on (the user changing it during a test, 2026-12-17): the frames keep their size
  (2560x1440 at 100%, 125% and 166%), so the scale is read at each move from GNOME's DisplayConfig
  (`org.gnome.Mutter.DisplayConfig.GetCurrentState`, the logical monitor whose mode is the frame's size; the portal's
  size elsewhere). A session started at one scale kept its old mapping after a change (the new scale read right, the
  pointer off the spot from then on), so when the scale differs from the session's the helper opens a new one (the
  restore token: no dialog) once the scale reads the same twice half a second apart. Fresh sessions at 166%
  (1536x864 logical) and 125% hit the centre, the right edge, the top-right corner and the dock exactly; in one
  session switched 125% -> 166% -> 100% every step after a change was on the spot (06 at 166%, 08-15 at 100%), the
  step during each change was not (GNOME still applying it). With the settle wait, a second session switched
  100% -> 133% -> 166% -> 100% -> 200% -> 125% within 40 s: on the spot at 133%, 166%, 200% and in all six steps at 125%
  once the changes ended; the steps off the spot were those while the user moved the mouse in Settings, which moves
  the same pointer between the move and the screenshot, so they say nothing either way.
  Fast specialized sub-agent (`gui_click(target=...)`, `gui_locate`, `gui_do`): dual-model `MAI-UI-8B` on free
  GPU 1 (`11/12` dead-center ≤12 px, `4.2 px` median w/ native zoom) and `MAI-UI-2B` on CPU (`4,140 ms` cold at
  12 physical cores) when both GPUs are occupied (`./local/fetch.sh gui-agent`, `7.3 GB`); the router automatically
  releases GPU 1 before loading a new main model. Configured in `local/gui-agent.json`; details and benchmarks in
  `docs/GUI_AGENT.md`.
  A model stuck on one action: at 125% the dock's icons had moved and Qwen3.8-27B clicked an empty spot of it more
  than ten times in a row, each screenshot unchanged, the prompt's rule ignored. So a third identical action in a row
  that leaves the screen as it was (a 64x36 grey thumbnail of the screenshots before and after, mean difference under
  1 level) is refused before asking, with "look again and try another way, or stop and tell the user"; the same key
  three times when the screen changes (Tab, Page_Down) goes on. The next Maps run found the address with two dock
  clicks (the first on the wrong icon).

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
  context in use, active mode badges (`PLAN`, `AUTO`, `GOAL`, `ORCH`, `ORCH:PLAN`, `ORCH:EXEC`, `ORCH:REVIEW`), this conversation's cache hit and reused tokens
  (`cache hit 97%, reused 18.9M`), the thinking level and the model - one request's own numbers are in `/tokens`, so
  the line stays short; `-p` and piped output have none. When background jobs (`JOBS`), scheduled tasks (`SCHEDULE`),
  or an `in_progress` `TODO` step exist, each one stays on its own pinned row above the status bar (up to 6 rows,
  refreshed every second
  and immediately on state changes) until they finish.
- `--agent` (or `/agent on`): the model gets tools - `read_file`, `write_file`, `edit_file`, `list_dir`,
  `run_command` (bash in the working directory, the output cut to 8 KB) - and the chat runs them until an answer
  without calls (at most 50 steps, 1000 with `--long-task` or `/long`; Ctrl+C stops). Reads and listings inside the working directory go ahead; a write,
  an edit (shown as a diff first) or a command (shown first) asks y / n / a (always, for that tool, this session);
  a path outside asks y / n / a, and "a" allows only that one path, this session (never the whole tool: it would
  open the whole disk); `--auto-approve` asks only for paths outside, which always ask. Without `--system` the agent gets a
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
- `--agents-md`: AGENTS.md (else CLAUDE.md, AGENT.md, GEMINI.md) of each folder from the repository's root down to
  the working directory goes in the agent's system prompt, read once per conversation, each file named on the screen
  when loaded; without it, a `read_file` of such a file is named on the screen too.
- `/auto-approve [on|off]` (alias `/yes`; no argument: switches): `--auto-approve` turned on or off inside the chat, for the rest of the session;
  a path outside the working directory, `run_command` in plan mode and `free_gpu` still ask, as with `--auto-approve`.
  `--auto-approve` was called `--yes` until 2026-12-15; the old name still works, here and in `./almond telegram`.
- `--long-task` (env `ALMOND_LONG_TASK=1`; `/long [on|off]` switches it in the chat): one turn of the agent goes on
  for up to 1000 steps (tool calls and their answers) instead of 50, for long work such as a refactor or a build to
  fix; the conversation is compacted as usual when it fills the context, and Ctrl+C stops it at any step. Without
  it, the line that says the agent stopped after 50 steps names `/long`. The Telegram bot: `"long_task": true` in
  `local/telegram.json`.
- `--mcp-config FILE` (env `ALMOND_MCP_CONFIG`; `"mcp_config"` in `local/telegram.json` for the bot): the tools of
  the MCP servers in FILE, Claude Desktop's format (`{"mcpServers": {"name": {"command": ..., "args": [...]}}}` or
  `{"url": ...}`), named `server__tool`, through the server's own client (`serve/mcp.py`). The list is read once at
  the start, so it does not change under a conversation; each call asks y / n / a like a command (buttons on
  Telegram; `--auto-approve` does not ask). Checked with Inkling 2 Mini and `serve/mcp_fake_server.py`: asked to add 1234 and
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
  conversation goes on), `/save [NAME]`, `/sessions`, `/load N|NAME [full]` (shows the last 5 turns by default,
  summarizing tool calls; `full` prints every turn), `/rename`,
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
- Orchestrator (`--planner MODEL --executor MODEL`, `--orch`, `/orch`; full guide: [docs/ORCHESTRATOR.md](ORCHESTRATOR.md)):
  plans read-only with a larger model on the main conversation (preserving its history and disk KV cache), then
  switches sequentially through the router to a smaller, faster model to execute the approved plan in a clean
  isolated context (sharing `cwd`, approvals and `/revert` checkpoints). The executor gets
  `hand_back(reason, completed, remaining)` to return control when the codebase diverges or checks fail
  unexpectedly. The planner ends with `ORCH: DIRECT` when no edits are needed (no switch), `ORCH: DONE` after
  review, or `ORCH: REPLAN` for another round up to `--orch-rounds` (default 3). At the manual approval prompt: `y`
  executes on the executor, `s` runs on the planner itself, `n` (or a free-text reply) sends notes to revise the
  plan, and `o`/Enter stops. `--orch-auto` runs plan -> execute -> review automatically (`--orch-review
  ask|always|never`; defaults to `ask` in manual mode and `always` with `--orch-auto`). Optional thinking levels per
  role: `--planner-think`, `--executor-think`. Subcommands: `/orch PLANNER EXECUTOR`, `/orch on|off`,
  `/orch auto [on|off]`, `/orch review [ask|always|never]`, `/orch rounds [1-10]`,
  `/orch think planner|executor [LEVEL|default]`, `/orch save` (writes `local/orchestrator.json`, gitignored):

  ```json
  {
    "planner": "glm-5.3-flash",
    "executor": "qwen4-35b-a3b",
    "planner_think": "max",
    "executor_think": "low",
    "auto": false,
    "review": "ask",
    "max_rounds": 3
  }
  ```

  When an executor is configured on a routed session, regular `/plan` also offers `e: execute with <executor>` at
  approval. `/tokens` breaks down usage by `planner` and `executor` when used.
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
- `/diff` (shows a colored unified diff of the files the agent changed in the last turn, from the same checkpoint as
  `/revert`), `/copy [code]` (copies the last answer or its last fenced code block via `wl-copy` / `xclip` / `xsel`),
  `/verbose [on|off]` (compact output is the default: 1-line thinking header, relative paths, concise `run_command`
  summaries, diffs shown only in verbose mode — compact shows `(+A -R lines)` when asking for approval and `/diff`
  shows the full diff anytime — tool previews only on errors, timing footer on the final answer; `--verbose` or
  `ALMOND_VERBOSE=1` turns full output back on),
  `/jobs [log N [L]|stop N]` (`log N` prints the last `L` lines, default 40, even while the job runs).
- Type while the model answers: the keys do not mix into the answer, the line being written and the messages waiting
  show on the status bar (`N queued (↑ edit · ^N now)` when the line is empty), each Enter queues a message (a block pasted in
  one go is one), and they go in order when the turn ends, a `/` command too; `↑` pulls the last queued message back
  into the line to edit (multiline messages show `↵`, `←`/`→` move the cursor inside the line, and pressing `↑` while
  typing does not overwrite it); `Ctrl+N` (or typing `/queue now` + `Enter` while streaming) stops the current reply
  and sends the queued message immediately; a line left unfinished comes back on the prompt. `/queue` lists them,
  `/queue edit [N]` loads one into the prompt, `/queue clear` or `/queue drop N` drops them. Tab completes arguments for `model`,
  `think`, `set`, `load`, `delete`, `jobs` (`log`/`stop` + ids), `queue` (`now`/`edit`/`drop`/`clear` + ids), `schedule`
  (`stop` + ids), `orch`, `tools`, `copy`, `read`, `cd`, `export`, `image`, `audio` and `index`. Only while an answer streams:
  a tool's y / n / a reads the terminal as before.
  Checked in a pty against a stub server: two messages typed during an answer went in order, the third half-written
  came back on the prompt.
- `/free [COMMAND]`: the model unloaded through the router (its cards and RAM free), COMMAND run on the terminal
  (`/free` alone waits for Enter, for work elsewhere), then the same model loaded again and the chat goes on. The agent
  has the same with `run_command`'s `free_gpu` (it asks even with `--auto-approve`; no timeout, Ctrl+C stops it). The conversation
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

## Telegram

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
| `auto_approve` | `true`: as `--auto-approve`, no buttons before a write, an edit or a command (the old key `yes` still works) | `false` |
| `long_task` | `true`: up to 1000 agent steps per message instead of 50 | `false` |
| `url` | the router | `http://127.0.0.1:8150` |
| `api_key` | only for a router started with `--api-key` | none |

The command line goes over the file: `./almond telegram -m qwen27 --agent --auto-approve` (also `--cwd DIR`, `--web`); `-m`
loads the model before the bot starts, and stops with the router's reason if it does not load.

In the chat:

- An answer streams by editing one message: plain while it streams, then the model's Markdown shown formatted (bold,
  italic, code, code blocks, lists, links; plain text again if Telegram refuses it). Messages sent meanwhile wait
  their turn.
- The commands are in the chat's `/` menu, and the model knows them too: `/new`, `/model [NAME]`, `/agent on|off`,
  `/schedule` (as in the CLI), `/compact [NOTE]`, `/stop`, `/status`, `/help`.
- `/agent on`: the agent's tools in its directory; each write, edit and command asks with Yes / No / Always buttons
  (`--auto-approve`: they do not), its questions come with buttons too. Each tool call is one message: the command or path in monospace,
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

## Thinking levels and other programs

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
and encoded in 0.2 s; encoded images are kept (256 by default, `ALMOND_VISION_CACHE`), and Glimmer/Mistral skip
encoding images already inside the live KV prefix, so long screenshot conversations never re-encode them.
After any batch prompt (an image's, or text over ~128 new tokens) the next request opens the expert cache again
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
re-rendered tail a few tokens back included). They are also saved in `local/conv-cache-1214` (`--conversation-disk`,
up to 32 GiB), so a restarted server resumes a session instead of reading it again
([docs/ds4/V41_EXACT_FAST.md](docs/ds4/V41_EXACT_FAST.md), "The conversation pool", "Conversations on disk"). GLM's
keeps its conversations in `local/glm-slots` (`ALMOND_GLM_SLOT_KEEP`, docs/MODELS.md, "Sessions on disk"). Qwen's
parks up to 4 conversations in RAM (8 GiB at most, sized from the free RAM; `--conversation-cache-mib`) and resumes the
one a request continues.
`./almond --sessions` shows those folders and their size (the engines' own caches, files named by a hash of their
prompt, which a server reuses by itself when a conversation comes back; the chats to resume are `./almond --chats`, `./almond --clear-chats [-m MODEL]` moves them to the trash, with their copies in `local/chats/compacted/`), `./almond --clear-sessions` moves them to the trash (`-m qwen` only Qwen's, likewise `deepseek`, `glm`; with no
engine running), and `--monitor` shows them too.
