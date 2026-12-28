# Sequential Planner / Executor Orchestrator

The CLI orchestrator (`tools/cli/orchestrator.py`) lets a larger, stronger model **plan** a task in read-only mode
and a smaller, faster model **execute** the approved plan in a clean context, with optional review and re-planning.
It is opt-in: default `./almond` behavior is unchanged unless enabled by flags or `/orch`.

## Why sequential switching

On two RX 7900 XTX cards, the large models (`ds41`, `glm`, `qwen`, `mistral-5-flash`, `hy4`) use both GPUs and most
of host RAM, so a second model cannot stay resident alongside them. The orchestrator therefore switches models
**once per phase** through the router (`POST /models/load`), rather than per tool call:

- **Planner** runs on the main conversation, preserving its history and the engine's conversation cache on disk
  (`conversation_dir`, `--conversation-disk`, `ALMOND_GLM_SLOT_DIR`) for any review or re-plan step.
- **Executor** runs in an isolated clean context (`Chat` clone receiving only the user request and the approved
  plan), sharing `cwd`, session approvals and the `/revert` checkpoint.

## Quick start

```sh
# Manual mode (default): asks before switching to the executor and optionally for review
./almond --planner glm --executor qwen4

# Automatic mode: plan -> execute -> review up to --orch-rounds (default 3)
./almond --planner ds41 --executor qwen4 \
  --planner-think max --executor-think low \
  --orch-auto --orch-review always
```

Enabling `--orch`, `--planner` or `--executor` turns `--agent` on automatically and loads the planner first (when
`-m` and `-c` are not given), avoiding an extra load of the router's default model.

## CLI options

| flag | what | default |
| --- | --- | --- |
| `--orch` | Enable orchestrator using `local/orchestrator.json` (and any flag overrides) | off |
| `--planner MODEL` | Planner model alias or id (same matching rules as `-m`; implies `--agent`) | saved config |
| `--executor MODEL` | Executor model alias or id (implies `--agent`) | saved config |
| `--planner-think LEVEL` | Thinking level for the planner | model default |
| `--executor-think LEVEL` | Thinking level for the executor | model default |
| `--orch-auto` | Hand off to executor and re-plan on `hand_back` without prompting | off (manual) |
| `--orch-review MODE` | Post-execution review: `ask`, `always` or `never` | `ask` (manual) / `always` (with `--orch-auto`) |
| `--orch-rounds N` | Maximum plan/execute/review rounds per turn | `3` |

Both `--planner` and `--executor` must be set (either on the command line or saved in `local/orchestrator.json`).

## Interactive commands (`/orch`)

| command | what |
| --- | --- |
| `/orch` | Show current configuration, active phase and router warning (if any) |
| `/orch PLANNER EXECUTOR` | Validate both models, set them, enable the orchestrator (and `--agent` if off) |
| `/orch on` / `/orch off` | Turn orchestrator on (reloading saved pair if needed) or off |
| `/orch auto [on\|off]` | Toggle or set automatic handoff/re-plan |
| `/orch review [ask\|always\|never]` | Show or set post-execution review behavior |
| `/orch rounds [1-10]` | Show or set maximum rounds per turn |
| `/orch think planner\|executor [LEVEL\|default]` | Show, set or reset a role's thinking level |
| `/orch save` | Write current settings to `local/orchestrator.json` |

Tab completes `/orch` subcommands, model ids from the router, `on`/`off`, `ask`/`always`/`never`, `planner`/`executor`,
and thinking levels for the configured role model.

When an executor is configured on a routed session, regular `/plan` also offers `e: execute with <executor>` at
its approval prompt to hand off that single plan without turning full orchestration on.

## Saved configuration (`local/orchestrator.json`)

`local/orchestrator.json` is gitignored and written by `/orch save`:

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

CLI flags override values from this file; omitting `--orch-review` when `--orch-auto` is passed sets `review` to
`always`.

## Turn lifecycle

1. **PLAN** (`ORCH:PLAN` in the status bar): the planner runs with `agent.plan = True` (read-only: `write_file`,
   `edit_file`, `edit_files`, `apply_patch`, `schedule`, `schedule_stop`, `job_stop` and mutating `gui_*` tools are
   refused; commands ask every time).
   - If the request needs no edits or mutating actions, the planner answers directly and ends with a standalone last
     line `ORCH: DIRECT`; the turn ends without loading the executor.
   - Otherwise it writes a self-contained execution plan with ordered steps, exact file paths/symbols, verification
     commands, constraints and a `Hand back if:` list.
2. **APPROVE** (manual mode only):
   - `y` / `yes` / `si` / `sì`: switch to the executor and run the plan.
   - `s` / `same`: exit plan mode and execute on the planner itself (no switch).
   - `n` / `no`: enter notes for the planner to revise the plan.
   - `o` / `off` / empty Enter: stop and return to the prompt.
   - Any reply of 2+ characters: sent directly to the planner as revision notes.
   - Non-interactive manual mode prints the plan and returns without waiting on stdin.
3. **EXEC** (`ORCH:EXEC`): the router switches to the executor with `executor_think` and starts a clean `Chat`
   clone containing only the user request and the approved plan (with any trailing `ORCH: ...` marker stripped).
   The executor shares `cwd`, session approvals and the `/revert` checkpoint, and receives one extra tool:
   - `hand_back(reason, completed, remaining)`: stops execution immediately (remaining tool calls in the same reply
     are marked `"skipped: stopped"` and no extra executor turn runs) and returns control to the planner.
   At the end, `collect_exec_report()` gathers created/modified files from the turn checkpoint, a compact unified
   diff (capped at 6,000 characters), and best-effort `git status --short`.
4. **REVIEW / RE-PLAN** (`ORCH:REVIEW`, optional):
   - On `hand_back`: asks `Return to <planner> to re-plan? [Y/n]` in manual mode, or returns automatically in auto
     mode (until `max_rounds` is reached).
   - On completion/error: follows `review` (`never` stops immediately, `ask` prompts `[y/N]`, `always` returns to
     the planner).
   - The planner inspects the report and ends with `ORCH: DONE` (final summary) or `ORCH: REPLAN` (focused
     corrective plan for another round, up to `max_rounds`).

If the turn stops without returning to the planner, Almond appends a `[Almond, orchestrator]` user note and the
executor's summary assistant message (tagged with the executor's `model` id) to keep conversation history valid.
`[Almond, orchestrator]` is listed in `ALMOND_NOTES`, so `/undo`, `/edit` and `/retry` skip internal handoff notes.

## Observability and undo

- **Status bar**: shows `ORCH` when idle and active, or `ORCH:PLAN`, `ORCH:EXEC`, `ORCH:REVIEW` during a turn
  (without duplicating `PLAN` during `ORCH:PLAN`).
- **`/status`**: displays the active pair, thinking levels, mode, review setting and round cap.
- **`/tokens`**: adds indented `planner` and `executor` rows below `this conversation` once requests have run.
- **`/diff` and `/revert`**: work over the executor's edits because both roles share `agent.ckpt`.

## Requirements and verification

- Requires the router (`./almond serve` / `--router`). Single-model servers cannot switch models and fail with a
  clear error message.
- Unit tests: `.venv/bin/python -m unittest tests.cli.test_orchestrator` (covers config persistence, marker parsing,
  `ORCH: DIRECT`, manual approval + clean context + `/revert`, revision notes + `same`, auto `hand_back` ->
  `ORCH: REPLAN` -> `ORCH: DONE`, `max_rounds` cap, `/plan` handoff, non-routed error, `/orch` commands, Tab
  completion and status bar badges with a stub router; no live GPU run measured yet).
