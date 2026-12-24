# almond-tune: audit, sweep and ABBA A/B for zero-loss optimizations

`./almond-tune` (`tools/tune/almond_tune.py`, Textual UI in `tools/tune/tune_ui.py`) checks a model's configuration
against the zero-loss runtime optimizations implemented across Almond's engines, inspects recent engine logs for
bottlenecks, runs non-destructive server sweeps or alternated ABBA A/B benchmarks, verifies greedy parity, and
optionally applies winning packs to the configuration.

    ./almond-tune                                      # interactive Textual UI (Audit / Tune / Reports)
    ./almond-tune audit                                # audit every local/*-local.json (no GPU needed)
    ./almond-tune audit local/my-new-model-local.json  # audit one configuration
    ./almond-tune list                                 # list registered zero-loss packs and anti-patterns
    ./almond-tune sweep local/qwen4-q8-local.json      # benchmark baseline and each applicable pack
    ./almond-tune ab local/qwen4-q8-local.json --rounds 2 --parity --apply

## Interface (`./almond-tune`)

Three tabs (keys `1`, `2`, `3`; `r` refreshes, `q` quits):

- **Audit**: shows host hardware (CPU cores/CCDs, RAM, GPUs and effective PCIe link widths along upstream bridges,
  flagging asymmetric links such as x16 + chipset x2), lists every `local/*-local.json` with its engine, applied packs,
  missing packs and recent log warnings, and opens any selected config directly in **Tune**.
- **Tune (Sweep / ABBA)**: lets you pick any config from `local/` or load a custom path for a new model/quantization,
  tick which zero-loss packs and prompt sizes (`short`, `18k`, `64k`) to test, toggle greedy parity checking, stream
  live server timings, view the ABBA delta table, and apply verified packs (with optional sibling `-vision.json` update).
- **Reports**: browses saved sweep and ABBA JSON reports in `local/tune/`.

## How `sweep` and `ab` run

- Every trial generates a temporary non-destructive config: `--expert-profile-save` / `--rank-save` are stripped,
  disk conversation slots and `fit_max_tokens` are disabled so each prompt decodes a fixed 300 tokens (`--max-tokens`),
  and `almond-power-tune` is invoked when installed (`full` / `cpu` / `off` selected automatically per model config,
  keeping NVMe APST on so the SSD can sleep on models without SSD decode reads; see `tools/cli/launch.py` and
  `local/power-tune.sh`).
- `ab` runs an alternated **ABBA** schedule (`base-r1 -> opt-r1 -> opt-r2 -> base-r2` for `--rounds 2`) with
  `temperature: 0`, `reasoning_effort: none`, and unique session prefixes so cached prefixes are never reused.
- `--parity` sends an extra fixed greedy prompt (`temperature: 0`, 64 tokens) to both baseline and candidate and checks
  that the generated text matches verbatim.
- `--apply` writes changes to the target config (and sibling `-vision.json`, unless `--no-vision`) **only** when the
  candidate wins by at least `+1.5%` on one or more metrics, has no regression worse than `-2.0%`, and passes parity.

## Registered packs and anti-patterns

Packs cover all six Almond engine paths (`ds41`, `glm`, `hy4`, `qwen`, `qwen35`, `inkling`) and correspond to the
measured zero-loss recipe in `docs/OPTIMIZATION_PLAYBOOK.md`. Known non-winners (`ALMOND_PEER_TIER2`,
`ALMOND_PEER_ADAPT_INFLIGHT=1` on DeepSeek, `GGML_CUDA_Q8_REUSE` / `ALMOND_MMVQ_ROWS` on Qwen3.8-27B MTP,
`ALMOND_HIP_WMMA` on Qwen3.8-Flash-Next) are flagged as anti-patterns during `audit`.

## Options

| Command / Option | |
|---|---|
| `audit [CONFIG...] [--json]` | hardware, missing zero-loss packs, anti-patterns, and log diagnostics (no GPU needed) |
| `list` | show all registered packs and known anti-patterns |
| `sweep CONFIG` | benchmark baseline, each applicable pack, and combined `all` |
| `ab CONFIG` | run alternated ABBA server A/B |
| `--only short,18k,64k` | prompt sizes to benchmark (default `short,18k,64k`) |
| `--packs a,b` | specific pack IDs (default: all missing applicable packs) |
| `--rounds N` | A/B rounds (default `2` = ABBA) |
| `--max-tokens N` | decoded tokens per prompt (default `300`) |
| `--port N` | local server port (default `8150`) |
| `--parity` | compare deterministic greedy output (`temperature: 0`) between baseline and candidate |
| `--apply` | apply winning packs to `CONFIG` (and sibling `-vision.json`) only if A/B and parity pass |
| `--no-vision` | with `--apply`, do not update sibling `-vision.json` |

## Tests

    .venv/bin/python -m unittest tools.tune.test_almond_tune -v

Covers engine detection, pack applicability (multi-GPU, asymmetric PCIe, MTP verify, Qwen4 vs Flash-Next), log
diagnostics, non-destructive benchmark config stripping, ABBA verdict logic, and a headless Textual TUI smoke test.
