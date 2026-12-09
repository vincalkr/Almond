# almond-fetch: GGUF quantizations from Hugging Face

`./almond-fetch` (`tools/fetch/hf_fetch.py`) downloads one or more quantizations of a Hugging Face GGUF repository
into `models/` with aria2c.

    ./almond-fetch https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF

It reads the repository's file list from the Hugging Face API (`/api/models/OWNER/NAME/tree/REV?recursive=true`),
groups the `.gguf` files by quantization and opens a checklist (Textual):

- Space ticks a quantization, Enter (or d) downloads the ticked ones, q quits; the total size of the selection is shown.
- Split shards (`-00001-of-00002`) and sub-folders (Unsloth's `UD-Q4_K_XL/...`) form one entry with their total size.
- The mmproj (image encoder) and MTP files are separate "extra" entries, ticked on their own.

The files go to `models/<repo-name>/`, keeping the repository's folder layout, one file at a time with 4 aria2c
connections each (`-c N` to change). `aria2c -c` resumes an interrupted download when run again; at the end each
file's size is checked against the one the repository gives. `HF_TOKEN` in the environment is sent for gated or
private repositories.

## Options

| Option | |
|---|---|
| `REPO` | `https://huggingface.co/OWNER/NAME` (a `/tree/REV` link sets the revision) or `OWNER/NAME` |
| `--list` | only list the quantizations and the extra files with their sizes |
| `-q QUANT` | download this quantization without the checklist (repeatable, case-insensitive) |
| `--mmproj` | with `-q`: also every extra file (mmproj, MTP) |
| `-c N` | aria2c connections per file (default 4) |
| `-o DIR` | destination folder (default `models/<repo-name>`) |
| `--rev REV` | branch or revision (default `main`) |

Examples:

    ./almond-fetch unsloth/Qwen4-35B-A3B-GGUF --list
    ./almond-fetch unsloth/Qwen4-35B-A3B-GGUF -q UD-Q4_K_XL -q Q8_0 --mmproj

## Checked

2026-12-09, `--list` on `unsloth/Qwen4-35B-A3B-GGUF`: 23 quantizations (UD-IQ1_S 19.8 GiB to BF16 108.6 GiB),
3 mmproj and 5 MTP files. The checklist and an aria2c download had not been run yet.

Downloading a model does not make Almond serve it: a configuration in `local/` and an engine path for its
architecture are still needed (docs/MODELS.md). `local/fetch.sh` stays the way to fetch and prepare the models
Almond serves.
