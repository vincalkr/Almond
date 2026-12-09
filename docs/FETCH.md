# almond-fetch: GGUF quantizations from Hugging Face

`./almond-fetch` (`tools/fetch/hf_fetch.py`) downloads one or more quantizations of a Hugging Face GGUF repository
into `models/` with aria2c.

    ./almond-fetch https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF

It reads the repository's file list from the Hugging Face API (`/api/models/OWNER/NAME/tree/REV?recursive=true`),
groups the `.gguf` files by quantization and opens a Textual screen:

- Space ticks a quantization, Tab moves to the folder field, Enter downloads the ticked ones, Esc quits; the total size
  of the selection is shown.
- Split shards (`-00001-of-00002`) and sub-folders (Unsloth's `UD-Q4_K_XL/...`) form one entry with their total size.
- The mmproj (image encoder) and MTP files are separate "extra" entries, ticked on their own; so are the files
  Unsloth names `.gguf_file` (the imatrix `imatrix_unsloth.gguf_file`, the separate Engram/PLE tables
  `engram/*.gguf_file`), which are saved as `.gguf`, what the tools read.
- The folder field holds `models/<repo-name>/` (or `-o DIR`); change it or leave it. The download does not start if
  the files missing there do not fit in the free space.

The download then runs in the same screen: a progress bar per file with downloaded size, speed and time left, and one
for the total. aria2c runs with its RPC on a random port of 127.0.0.1 with a random secret; the screen reads the
progress from it twice a second. The files keep the repository's folder layout, one file at a time with 4 aria2c
connections each (`-c N` to change). Esc during a download stops aria2c; run again and tick the same entries to resume
(`aria2c -c`). At the end each file's size is checked against the one the repository gives; aria2c's output is in
`.hf_fetch.log` in the folder. `HF_TOKEN` in the environment is sent for gated or private repositories.

With `-q` there is no screen: aria2c prints its own progress in the terminal.

## Options

| Option | |
|---|---|
| `REPO` | `https://huggingface.co/OWNER/NAME` (a `/tree/REV` link sets the revision) or `OWNER/NAME` |
| `--list` | only list the quantizations and the extra files with their sizes |
| `-q QUANT` | download this quantization without the checklist (repeatable, case-insensitive) |
| `--mmproj` | with `-q`: also the mmproj and MTP files (not the `.gguf_file` extras: the Engram tables are 10-38 GB) |
| `-x TEXT` | an extra file whose path contains TEXT, e.g. `-x imatrix` (repeatable; with or without `-q`) |
| `-c N` | aria2c connections per file (default 4) |
| `-o DIR` | destination folder (default `models/<repo-name>`) |
| `--rev REV` | branch or revision (default `main`) |

Examples:

    ./almond-fetch unsloth/Qwen4-35B-A3B-GGUF --list
    ./almond-fetch unsloth/Qwen4-35B-A3B-GGUF -q UD-Q4_K_XL -q Q8_0 --mmproj
    ./almond-fetch unsloth/Qwen4-35B-A3B-GGUF -x imatrix

## Checked

2026-12-09, `--list` on `unsloth/Qwen4-35B-A3B-GGUF`: 23 quantizations (UD-IQ1_S 19.8 GiB to BF16 108.6 GiB),
3 mmproj and 5 MTP files. Through the screen (driven by Textual's test pilot, folder changed in the field):
`mmproj-F16.gguf` (0.84 GiB) downloaded in under 8 s, bars to "done", sizes checked, aria2c shut down.

Downloading a model does not make Almond serve it: a configuration in `local/` and an engine path for its
architecture are still needed (docs/MODELS.md). `local/fetch.sh` stays the way to fetch and prepare the models
Almond serves.

2026-12-09, `-x imatrix` on `unsloth/Qwen4-35B-A3B-GGUF`: `imatrix_unsloth.gguf_file` (371 MB) saved as
`models/Qwen4-35B-A3B-GGUF/imatrix_unsloth.gguf`; llama-quantize reads it (632 entries, 93 chunks of Unsloth's
calibration text).
