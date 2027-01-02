"""tools/cli/orchestrator.py - sequential planner/executor orchestration for Almond's CLI.

Plans with a larger, stronger model in read-only mode (on the main conversation, preserving its history and KV
cache on disk), then switches models via the router and executes the approved plan with a smaller, faster model
in a clean isolated context (sharing cwd, approvals and /revert checkpoints).  Optionally returns to the planner
for review or re-planning when the executor finishes or calls `hand_back`.
"""
from __future__ import annotations

import difflib
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

try:
    from common import client as _client
    CONFIG_PATH = _client.resolve_root(__file__, parents=2) / "local" / "orchestrator.json"
except ImportError:
    import client as _client  # type: ignore[no-redef]
    CONFIG_PATH = _client.resolve_root(__file__, parents=2) / "local" / "orchestrator.json"
REVIEW_MODES = ("ask", "always", "never")
DIFF_CAP = 6000
USAGE_KEYS = ("requests", "prompt_tokens", "cached", "read", "output", "prompt_ms", "decode_ms")

# Bound by almond_cli.py at import time (same pattern as agent_extra.py: avoids circular imports).
cli = None

HAND_BACK_TOOL = {
    "type": "function",
    "function": {
        "name": "hand_back",
        "description": (
            "Stop execution immediately and hand control back to the Planner when the codebase does not match "
            "the plan, an unexpected design decision arises, or a test/command fails in an unexpected way. "
            "Do not guess or improvise past the plan."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Concise reason why control is handed back to the Planner.",
                },
                "completed": {
                    "type": "string",
                    "description": "Steps or files already completed before handing back.",
                },
                "remaining": {
                    "type": "string",
                    "description": "What remains to be done or what failed.",
                },
            },
            "required": ["reason"],
        },
    },
}

ORCH_PLAN_NOTE = (
    "[Almond, orchestrator] You are the Planner, working in read-only mode: read files, list directories, search "
    "and read the web; run only commands that change nothing (each one asks the user). write_file, edit_file, "
    "edit_files, apply_patch, schedule, schedule_stop, job_stop and mutating gui_* tools are refused. "
    "Do not carry out edits yourself.\n"
    "- If the user's request is a pure question, explanation, or review that requires NO edits or mutating actions, "
    "answer it directly and end your response with a standalone last line:\n"
    "ORCH: DIRECT\n"
    "- Otherwise, write a complete, self-contained execution plan for a smaller, faster Executor model that will "
    "NOT see your exploration history. Include:\n"
    "  1. Ordered concrete steps with exact file paths, symbols/functions, and exact changes to make.\n"
    "  2. Verification commands and their expected outcomes.\n"
    "  3. Constraints and pitfalls to avoid.\n"
    "  4. A short 'Hand back if:' list specifying when the Executor must call hand_back instead of improvising.\n\n"
)

ORCH_PLAN_MORE = (
    "[Almond, orchestrator] The user did not approve the plan yet. Revise the plan with their notes:\n\n"
)

ORCH_EXEC_BRIEF = (
    "[Almond, orchestrator] You are the Executor implementing an approved plan from the Planner in a clean context.\n"
    "Follow the plan strictly and run its verification commands. Report results exactly as tools print them.\n"
    "If the codebase does not match the plan, an unexpected design decision arises, or verification fails in an "
    "unexpected way, call hand_back(reason, completed, remaining) immediately instead of improvising.\n"
    "When finished, write a concise summary of changes made and verification results.\n\n"
    "## User request\n{user_request}\n\n"
    "## Approved plan\n{plan}\n"
)

ORCH_REVIEW_NOTE = (
    "[Almond, orchestrator] Execution round {round_num}/{max_rounds} by {executor_id} finished "
    "(status: {status}).\n"
    "{hand_back_block}"
    "{files_block}"
    "{diff_block}"
    "## Executor summary\n{exec_summary}\n\n"
    "Inspect the result (read files or run read-only checks if needed).\n"
    "- If the task is complete and verified, give the user a brief final summary and end with a standalone last line:\n"
    "ORCH: DONE\n"
    "- If fixes or follow-up steps are needed, output a focused, self-contained corrective plan for the Executor "
    "and end with a standalone last line:\n"
    "ORCH: REPLAN"
)


@dataclass
class OrchConfig:
    enabled: bool = False
    planner: str = ""
    executor: str = ""
    planner_think: str | None = None
    executor_think: str | None = None
    auto: bool = False
    review: str = "ask"
    max_rounds: int = 3


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Safely load saved orchestrator defaults; returns {} when missing or malformed."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_config(cfg: OrchConfig, path: Path = CONFIG_PATH) -> Path:
    """Write orchestrator defaults to JSON (creating parent directories if needed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "planner": cfg.planner,
        "executor": cfg.executor,
        "planner_think": cfg.planner_think,
        "executor_think": cfg.executor_think,
        "auto": bool(cfg.auto),
        "review": cfg.review if cfg.review in REVIEW_MODES else "ask",
        "max_rounds": max(1, int(cfg.max_rounds)),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def parse_marker(text: str) -> str | None:
    """Return 'direct', 'done', 'replan', or None from the last 3 non-empty lines."""
    lines = [x.strip().strip("*`_ ").upper() for x in (text or "").splitlines() if x.strip()]
    for line in reversed(lines[-3:]):
        if line in ("ORCH: DIRECT", "ORCH:DIRECT"):
            return "direct"
        if line in ("ORCH: DONE", "ORCH:DONE"):
            return "done"
        if line in ("ORCH: REPLAN", "ORCH:REPLAN"):
            return "replan"
    return None


def strip_marker(text: str) -> str:
    """Remove a trailing standalone ORCH: DIRECT/DONE/REPLAN marker line from text."""
    lines = (text or "").rstrip().splitlines()
    for idx in range(len(lines) - 1, max(-1, len(lines) - 4), -1):
        norm = lines[idx].strip().strip("*`_ ").upper()
        if norm in ("ORCH: DIRECT", "ORCH:DIRECT", "ORCH: DONE", "ORCH:DONE", "ORCH: REPLAN", "ORCH:REPLAN"):
            lines.pop(idx)
            break
    return "\n".join(lines).rstrip()


def _new_usage() -> dict:
    return {
        "requests": 0, "prompt_tokens": 0, "cached": 0, "read": 0,
        "output": 0, "prompt_ms": 0.0, "decode_ms": 0.0,
    }


def add_usage(dst: dict, src: dict) -> dict:
    """Accumulate usage counts from src into dst and return dst."""
    for k in USAGE_KEYS:
        dst[k] = dst.get(k, 0) + (src.get(k) or 0)
    return dst


def diff_usage(after: dict, before: dict) -> dict:
    """Return per-key delta (after - before) for usage counters."""
    out = _new_usage()
    for k in USAGE_KEYS:
        out[k] = (after.get(k) or 0) - (before.get(k) or 0)
    return out


def _rel_str(p: Path, root: Path) -> str:
    try:
        return str(p.resolve().relative_to(root.resolve()))
    except (OSError, ValueError):
        return str(p)


def collect_exec_report(
    ckpt,
    root: Path,
    *,
    summary: str = "",
    status: str = "completed",
    hand_back: dict | None = None,
    diff_cap: int = DIFF_CAP,
) -> dict:
    """Collect changed files, compact unified diff, and best-effort git status for an execution turn."""
    files: list[str] = []
    diff_chunks: list[str] = []
    if ckpt is not None and getattr(ckpt, "turns", None):
        _, saved = ckpt.turns[-1]
        for p, old in saved.items():
            rel = _rel_str(p, root)
            if old is False:
                files.append(f"{rel} (binary)")
                continue
            exists = p.is_file()
            if old is None and not exists:
                continue
            if old is None:
                files.append(f"{rel} (created)")
                try:
                    new_text = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                old_lines, new_lines = [], new_text.splitlines(keepends=True)
            elif not exists:
                files.append(f"{rel} (deleted)")
                old_lines, new_lines = old.splitlines(keepends=True), []
            else:
                try:
                    new_text = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if new_text == old:
                    continue
                files.append(f"{rel} (modified)")
                old_lines, new_lines = old.splitlines(keepends=True), new_text.splitlines(keepends=True)
            chunk = "".join(difflib.unified_diff(
                old_lines, new_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}", n=2
            ))
            if chunk:
                diff_chunks.append(chunk)

    diff_text = "".join(diff_chunks)
    if len(diff_text) > diff_cap:
        diff_text = diff_text[:diff_cap] + f"\n[... {len(diff_text) - diff_cap} characters truncated ...]\n"

    git_status = ""
    try:
        proc = subprocess.run(
            ["git", "status", "--short"], cwd=str(root), capture_output=True, text=True, timeout=5
        )
        if proc.returncode == 0:
            git_status = proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass

    return {
        "files": files,
        "diff": diff_text,
        "git_status": git_status,
        "summary": (summary or "").strip(),
        "status": status,
        "hand_back": hand_back,
    }


def _format_report_for_review(report: dict, round_num: int, max_rounds: int, executor_id: str) -> str:
    hb = report.get("hand_back")
    hb_block = ""
    if isinstance(hb, dict):
        parts = [f"- Reason: {hb.get('reason') or '(not given)'}"]
        if hb.get("completed"):
            parts.append(f"- Completed: {hb['completed']}")
        if hb.get("remaining"):
            parts.append(f"- Remaining: {hb['remaining']}")
        hb_block = "## Hand-back details\n" + "\n".join(parts) + "\n\n"

    files = report.get("files") or []
    git_st = report.get("git_status") or ""
    files_lines = []
    if files:
        files_lines.append("Checkpoint changes:\n" + "\n".join(f"- {f}" for f in files))
    if git_st:
        files_lines.append("git status --short:\n" + git_st)
    files_block = ("## Files changed\n" + "\n\n".join(files_lines) + "\n\n") if files_lines else ""

    diff = report.get("diff") or ""
    diff_block = f"## Diff\n```diff\n{diff.rstrip()}\n```\n\n" if diff.strip() else ""

    exec_summary = report.get("summary") or "(no summary text)"
    return ORCH_REVIEW_NOTE.format(
        round_num=round_num,
        max_rounds=max_rounds,
        executor_id=executor_id,
        status=report.get("status") or "completed",
        hand_back_block=hb_block,
        files_block=files_block,
        diff_block=diff_block,
        exec_summary=exec_summary,
    )


def _format_report_for_history(report: dict, executor_id: str) -> str:
    status = report.get("status") or "completed"
    lines = [f"[Executor {executor_id} — {status}]"]
    hb = report.get("hand_back")
    if isinstance(hb, dict) and hb.get("reason"):
        lines.append(f"Hand-back reason: {hb['reason']}")
        if hb.get("completed"):
            lines.append(f"Completed: {hb['completed']}")
        if hb.get("remaining"):
            lines.append(f"Remaining: {hb['remaining']}")
    if report.get("files"):
        lines.append("Changed files: " + ", ".join(report["files"]))
    if report.get("summary"):
        lines.append("")
        lines.append(report["summary"])
    return "\n".join(lines)


def _last_assistant_text(messages: list) -> str:
    for m in reversed(messages):
        if m.get("role") == "assistant":
            txt = cli.text_of(m.get("content")) if cli is not None else str(m.get("content") or "")
            if txt.strip():
                return txt
    return ""


class Orchestrator:
    def __init__(self, cfg: OrchConfig | None = None):
        self.cfg = cfg if cfg is not None else OrchConfig()
        self.phase: str = ""  # "", "PLAN", "EXEC", "REVIEW"
        self.usage_by_role: dict[str, dict] = {"planner": _new_usage(), "executor": _new_usage()}
        self.active_sub = None
        self.active_sub_meta: dict | None = None
        self.last_sub_id: str = ""

    @classmethod
    def from_args(cls, args, config_path: Path = CONFIG_PATH) -> "Orchestrator":
        """Build an Orchestrator by merging saved config defaults with CLI arguments."""
        saved = load_config(config_path)
        planner = getattr(args, "planner", None) or saved.get("planner") or ""
        executor = getattr(args, "executor", None) or saved.get("executor") or ""
        planner_think = getattr(args, "planner_think", None)
        if planner_think is None:
            planner_think = saved.get("planner_think") or None
        executor_think = getattr(args, "executor_think", None)
        if executor_think is None:
            executor_think = saved.get("executor_think") or None

        flag_orch = bool(getattr(args, "orch", False))
        flag_pair = bool(getattr(args, "planner", None) or getattr(args, "executor", None))
        enabled = flag_orch or flag_pair

        arg_auto = bool(getattr(args, "orch_auto", False))
        auto = True if arg_auto else bool(saved.get("auto", False)) if enabled else bool(saved.get("auto", False))

        arg_review = getattr(args, "orch_review", None)
        if arg_review in REVIEW_MODES:
            review = arg_review
        elif arg_auto:
            review = "always"
        elif saved.get("review") in REVIEW_MODES:
            review = saved["review"]
        else:
            review = "ask"

        arg_rounds = getattr(args, "orch_rounds", None)
        if arg_rounds is not None:
            max_rounds = max(1, int(arg_rounds))
        else:
            try:
                max_rounds = max(1, int(saved.get("max_rounds", 3)))
            except (TypeError, ValueError):
                max_rounds = 3

        cfg = OrchConfig(
            enabled=enabled,
            planner=str(planner),
            executor=str(executor),
            planner_think=str(planner_think) if planner_think else None,
            executor_think=str(executor_think) if executor_think else None,
            auto=auto,
            review=review,
            max_rounds=max_rounds,
        )
        return cls(cfg)

    @property
    def active(self) -> bool:
        return bool(self.cfg.enabled and self.cfg.planner and self.cfg.executor)

    def badge(self) -> str:
        if self.phase:
            return f"ORCH:{self.phase}"
        return "ORCH" if self.active else ""

    def short_summary(self) -> str:
        if not self.cfg.planner and not self.cfg.executor:
            return "-"
        state = "on" if self.active else "off"
        mode = "auto" if self.cfg.auto else "manual"
        p_th = f" ({self.cfg.planner_think})" if self.cfg.planner_think else ""
        e_th = f" ({self.cfg.executor_think})" if self.cfg.executor_think else ""
        return (
            f"{state} — planner: {self.cfg.planner or '?'}{p_th} -> "
            f"executor: {self.cfg.executor or '?'}{e_th} "
            f"[{mode}, review={self.cfg.review}, rounds={self.cfg.max_rounds}]"
        )

    def status_text(self, chat=None) -> str:
        lines = [
            f"orchestrator: {'on' if self.active else 'off'}",
            f"  planner     {self.cfg.planner or '-'}  (think: {self.cfg.planner_think or 'default'})",
            f"  executor    {self.cfg.executor or '-'}  (think: {self.cfg.executor_think or 'default'})",
            f"  mode        {'auto' if self.cfg.auto else 'manual'}",
            f"  review      {self.cfg.review}",
            f"  max rounds  {self.cfg.max_rounds}",
        ]
        if self.phase:
            lines.append(f"  phase       {self.phase}")
        if chat is not None and not getattr(chat, "routed", True):
            lines.append("  warning     not connected to the router (single-model server cannot switch models)")
        return "\n".join(lines)

    def validate(self, chat) -> tuple[dict, dict]:
        chat.refresh()
        if not chat.routed:
            raise RuntimeError("orchestrator needs the router (./almond serve), not a single-model server")
        avail = ", ".join(m["id"] for m in chat.models) or "(none)"
        planner_m = chat.find(self.cfg.planner) if self.cfg.planner else None
        if planner_m is None:
            raise RuntimeError(f"unknown planner model {self.cfg.planner!r}; available: {avail}")
        executor_m = chat.find(self.cfg.executor) if self.cfg.executor else None
        if executor_m is None:
            raise RuntimeError(f"unknown executor model {self.cfg.executor!r}; available: {avail}")
        return planner_m, executor_m

    def _notify_phase(self, detail: str = ""):
        hook = getattr(cli, "UI_HOOK", [None])[0] if cli is not None else None
        if hook is not None:
            try:
                hook.on_orch_phase(self.phase, detail)
            except Exception:
                pass

    def switch_role(self, chat, model_ref: str, think: str | None):
        target = chat.find(model_ref)
        if target is None:
            chat.refresh()
            target = chat.find(model_ref)
        if target is None:
            raise RuntimeError(f"unknown model {model_ref!r}")
        if chat.model is None or chat.model["id"] != target["id"]:
            levels = [v for v, *_ in (target.get("reasoning_levels") or [])]
            if chat.level is not None and levels and chat.level not in levels:
                chat.level = None
            chat.pick(target["id"])
        if think is not None:
            chat.set_level(think)
        else:
            chat.level = None

    def _run_planner_call(self, chat, text: str, out=None, images: list | None = None) -> bool:
        before = dict(chat.usage)
        ok = chat.ask_once(text, out=out, images=images)
        add_usage(self.usage_by_role["planner"], diff_usage(chat.usage, before))
        return ok

    def _notify_sub_changed(self):
        hook = getattr(cli, "UI_HOOK", [None])[0] if cli is not None else None
        if hook is not None and hasattr(hook, "on_sub_session_changed"):
            try:
                hook.on_sub_session_changed()
            except Exception:
                pass

    def _save_sub_session(self, parent_name: str, sub, meta: dict, status: str, existing_path: Path | None = None) -> Path | None:
        if not parent_name or not sub or not getattr(sub, "messages", None):
            return None
        try:
            sub_dir = cli.CHATS / "sub"
            sub_dir.mkdir(parents=True, exist_ok=True)
            round_num = int(meta.get("round") or 1)
            if existing_path is not None:
                path = existing_path
            else:
                stamp = time.strftime("%Y%m%d-%H%M%S")
                path = sub_dir / f"{parent_name}-exec-r{round_num}-{stamp}.json"
                idx = 1
                while path.exists():
                    path = sub_dir / f"{parent_name}-exec-r{round_num}-{stamp}-{idx}.json"
                    idx += 1
            data = {
                "parent": parent_name,
                "sub_role": str(meta.get("sub_role") or "executor"),
                "title": str(meta.get("title") or f"Exec · {meta.get('model') or '?'}"),
                "model": str(meta.get("model") or ""),
                "level": getattr(sub, "level", None),
                "round": round_num,
                "status": str(status or "completed"),
                "created": int(meta.get("created") or time.time()),
                "usage": dict(getattr(sub, "usage", None) or {}),
                "messages": list(sub.messages),
            }
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            return path
        except OSError:
            return None

    def resume_sub_session(self, chat, sub_path: Path, prompt: str = "", out=None) -> dict:
        """Resume a saved executor sub-session in place (same JSON file and clean isolated context)."""
        c = cli
        if not chat.agent:
            raise RuntimeError("orchestrator needs the agent (/agent on)")
        d = json.loads(sub_path.read_text(encoding="utf-8"))
        parent_name = str(d.get("parent") or getattr(chat, "name", "") or "")
        executor_id = str(d.get("model") or self.cfg.executor or "")
        if not executor_id:
            raise RuntimeError("no executor model recorded for this sub-session")
        round_num = int(d.get("round") or 1)
        prev_plan = chat.agent.plan
        self.phase = "EXEC"
        self._notify_phase(executor_id)
        try:
            chat.refresh()
            self.switch_role(chat, executor_id, d.get("level") or self.cfg.executor_think)
            sub = c.Chat.__new__(c.Chat)
            sub.__dict__.update({k: v for k, v in chat.__dict__.items()})
            sub.messages = list(d.get("messages") or [])
            sub.system = chat.system
            sub.name = None
            sub.goal = None
            sub.prefill = ""
            sub.plan = False
            sub.stopped = False
            before_usage = dict(d.get("usage") or c.usage_new())
            sub.usage = dict(before_usage)
            sub.ctx_used = 0
            sub.orch = self

            sub_agent = c.Agent(chat.agent.yes, chat.agent.web, chat.agent.on(), chat.agent.allow_tmp, chat.agent.allowed_dirs)
            sub_agent.root = chat.agent.root
            sub_agent.always = chat.agent.always
            sub_agent.allowed_paths = chat.agent.allowed_paths
            sub_agent.ckpt = chat.agent.ckpt
            sub_agent.gui = bool(chat.agent.gui and sub.takes_images())
            sub_agent.plan = False
            sub_agent.extra_tools = [HAND_BACK_TOOL]
            sub_agent.hand_back_data = None
            sub_agent.chat = sub
            sub.agent = sub_agent

            meta = {
                "parent": parent_name,
                "sub_role": str(d.get("sub_role") or "executor"),
                "title": str(d.get("title") or f"Exec · {executor_id}"),
                "model": executor_id,
                "round": round_num,
                "status": "running",
                "created": int(d.get("created") or time.time()),
            }
            self.active_sub = sub
            self.active_sub_meta = meta
            self._notify_sub_changed()

            cont = (prompt or "").strip() or (
                "[Almond, orchestrator] Continue where you left off and finish the remaining plan steps. "
                "Do not repeat work already completed above."
            )
            status = "error"
            try:
                ok = sub.ask_once(cont, out=out)
                delta = diff_usage(sub.usage, before_usage)
                add_usage(chat.usage, delta)
                add_usage(self.usage_by_role["executor"], delta)
                hb = sub_agent.hand_back_data
                if hb is not None:
                    status = "hand_back"
                elif sub.stopped:
                    status = "stopped"
                elif ok:
                    status = "completed"
                else:
                    status = "error"
                summary = _last_assistant_text(sub.messages)
                report = collect_exec_report(
                    chat.agent.ckpt, chat.agent.root,
                    summary=summary, status=status, hand_back=hb,
                )
                self._record_exec_in_history(
                    chat, executor_id, report,
                    note=f"[Almond, orchestrator] Resumed executor ({executor_id}, status: {status}).",
                )
                return report
            finally:
                saved_sub = self._save_sub_session(parent_name, sub, meta, status, existing_path=sub_path)
                if saved_sub is not None:
                    self.last_sub_id = saved_sub.stem
                self.active_sub = None
                self.active_sub_meta = None
                self._notify_sub_changed()
        finally:
            chat.agent.plan = prev_plan
            self.phase = ""
            self._notify_phase("")

    def _run_executor_once(self, chat, user_request: str, plan_text: str, executor_id: str, out=None, round_num: int = 1) -> dict:
        self.phase = "EXEC"
        self._notify_phase(executor_id)
        self.switch_role(chat, executor_id, self.cfg.executor_think)
        c = cli
        c.say(f"\n  {c.MAGENTA}▶ orchestrator · execute ({executor_id}){c.RESET} "
              f"{c.DIM}(clean context; hand_back enabled){c.RESET}")
        sub = c.Chat.__new__(c.Chat)
        sub.__dict__.update({k: v for k, v in chat.__dict__.items()})
        sub.messages = []
        sub.system = chat.system
        sub.name = None
        sub.goal = None
        sub.prefill = ""
        sub.plan = False
        sub.stopped = False
        sub.usage = c.usage_new()
        sub.ctx_used = 0
        sub.orch = self

        sub_agent = c.Agent(chat.agent.yes, chat.agent.web, chat.agent.on(), chat.agent.allow_tmp, chat.agent.allowed_dirs)
        sub_agent.root = chat.agent.root
        sub_agent.always = chat.agent.always
        sub_agent.allowed_paths = chat.agent.allowed_paths
        sub_agent.ckpt = chat.agent.ckpt
        sub_agent.gui = bool(chat.agent.gui and sub.takes_images())
        sub_agent.plan = False
        sub_agent.extra_tools = [HAND_BACK_TOOL]
        sub_agent.hand_back_data = None
        sub_agent.chat = sub
        sub.agent = sub_agent

        parent_name = str(getattr(chat, "name", "") or "")
        meta = {
            "parent": parent_name,
            "sub_role": "executor",
            "title": f"Exec · {executor_id}" + (f" (r{round_num})" if round_num > 1 else ""),
            "model": executor_id,
            "round": int(round_num),
            "status": "running",
            "created": int(time.time()),
        }
        self.active_sub = sub
        self.active_sub_meta = meta
        self._notify_sub_changed()

        brief = ORCH_EXEC_BRIEF.format(
            user_request=user_request,
            plan=strip_marker(plan_text),
        )
        status = "error"
        ok = False
        try:
            ok = sub.ask_once(brief, out=out)
            add_usage(chat.usage, sub.usage)
            add_usage(self.usage_by_role["executor"], sub.usage)

            hb = sub_agent.hand_back_data
            if hb is not None:
                status = "hand_back"
            elif sub.stopped:
                status = "stopped"
            elif ok:
                status = "completed"
            else:
                status = "error"

            summary = _last_assistant_text(sub.messages)
            report = collect_exec_report(
                chat.agent.ckpt, chat.agent.root,
                summary=summary, status=status, hand_back=hb,
            )
            c.say(f"\n  {c.MAGENTA}◀ executor done ({status}){c.RESET}")
            return report
        finally:
            saved_sub = self._save_sub_session(str(getattr(chat, "name", "") or parent_name), sub, meta, status)
            if saved_sub is not None:
                self.last_sub_id = saved_sub.stem
            self.active_sub = None
            self.active_sub_meta = None
            self._notify_sub_changed()

    def _record_exec_in_history(self, chat, executor_id: str, report: dict, note: str = ""):
        ts = time.strftime("%Y-%m-%d %H:%M")
        label = note or f"[Almond, orchestrator] Plan executed by {executor_id} (status: {report.get('status')})."
        chat.messages.append({"role": "user", "content": label, "time": ts})
        chat.messages.append({
            "role": "assistant",
            "content": _format_report_for_history(report, executor_id),
            "model": executor_id,
            "time": ts,
        })

    def execute_plan_once(self, chat, user_request: str, plan_text: str, out=None) -> bool:
        """Hand off an approved /plan directly to the configured executor."""
        c = cli
        try:
            chat.refresh()
            if not chat.routed:
                c.say(f"{c.RED}orchestrator needs the router (./almond serve), not a single-model server{c.RESET}")
                return False
            executor_m = chat.find(self.cfg.executor)
            if executor_m is None:
                c.say(f"{c.RED}unknown executor model {self.cfg.executor!r}{c.RESET}")
                return False
            report = self._run_executor_once(chat, user_request, plan_text, executor_m["id"], out=out)
            self._record_exec_in_history(
                chat, executor_m["id"], report,
                note=f"[Almond, orchestrator] Plan handed off to executor ({executor_m['id']}).",
            )
            return report["status"] == "completed"
        finally:
            self.phase = ""
            self._notify_phase("")

    def run_turn(self, chat, text: str, out=None, images: list | None = None) -> bool:
        """Run one full orchestrated turn: PLAN -> APPROVE -> EXECUTE -> optional REVIEW/REPLAN."""
        c = cli
        if not chat.agent:
            c.say(f"{c.RED}orchestrator needs the agent (/agent on){c.RESET}")
            return False
        try:
            planner_m, executor_m = self.validate(chat)
        except RuntimeError as e:
            c.say(f"{c.RED}{e}{c.RESET}")
            return False

        planner_id, executor_id = planner_m["id"], executor_m["id"]
        prev_plan = chat.agent.plan
        try:
            # Phase 1: PLAN
            self.phase = "PLAN"
            self._notify_phase(planner_id)
            self.switch_role(chat, planner_id, self.cfg.planner_think)
            chat.agent.plan = True
            c.say(f"\n  {c.CYAN}▶ orchestrator · plan ({planner_id}){c.RESET}")
            ok = self._run_planner_call(chat, ORCH_PLAN_NOTE + text, out=out, images=images)
            if not ok or chat.stopped:
                return ok

            plan_text = _last_assistant_text(chat.messages)
            if parse_marker(plan_text) == "direct":
                return True

            max_rounds = max(1, int(self.cfg.max_rounds))
            for round_num in range(1, max_rounds + 1):
                # Approval gate (manual mode only)
                if not self.cfg.auto:
                    hook = getattr(c, "UI_HOOK", [None])[0]
                    if not c.TTY and hook is None:
                        return True
                    while True:
                        if hook is not None:
                            action, note = hook.request_plan_gate(kind="orch_approve", executor_id=executor_id)
                            a = (action or "").strip().lower()
                            if not a or a in ("o", "off"):
                                return True
                            if a in ("y", "yes", "sì", "si"):
                                break
                            if a in ("s", "same"):
                                chat.agent.plan = False
                                self.phase = ""
                                self._notify_phase("")
                                before = dict(chat.usage)
                                ok = chat.ask_goal(c.PLAN_GO, out)
                                add_usage(self.usage_by_role["planner"], diff_usage(chat.usage, before))
                                return ok
                            if a in ("n", "no") and (note or "").strip():
                                ok = self._run_planner_call(chat, ORCH_PLAN_MORE + note.strip(), out=out)
                                if not ok or chat.stopped:
                                    return ok
                                plan_text = _last_assistant_text(chat.messages)
                                if parse_marker(plan_text) == "direct":
                                    return True
                                continue
                            return True
                        try:
                            raw = input(
                                f"{c.BOLD}execute plan with {executor_id}?{c.RESET} "
                                f"[y: yes / s: same model / n: notes / o: stop / or reply] "
                            ).strip()
                        except (EOFError, KeyboardInterrupt):
                            c.say("")
                            return True
                        a = raw.lower()
                        if not a or a in ("o", "off"):
                            return True
                        if a in ("y", "yes", "sì", "si"):
                            break
                        if a in ("s", "same"):
                            chat.agent.plan = False
                            self.phase = ""
                            self._notify_phase("")
                            before = dict(chat.usage)
                            ok = chat.ask_goal(c.PLAN_GO, out)
                            add_usage(self.usage_by_role["planner"], diff_usage(chat.usage, before))
                            return ok
                        if a in ("n", "no"):
                            try:
                                note = input(f"{c.BOLD}your notes:{c.RESET} ").strip()
                            except (EOFError, KeyboardInterrupt):
                                c.say("")
                                return True
                            if not note:
                                return True
                            ok = self._run_planner_call(chat, ORCH_PLAN_MORE + note, out=out)
                            if not ok or chat.stopped:
                                return ok
                            plan_text = _last_assistant_text(chat.messages)
                            if parse_marker(plan_text) == "direct":
                                return True
                            continue
                        if len(raw) >= 2:
                            ok = self._run_planner_call(chat, ORCH_PLAN_MORE + raw, out=out)
                            if not ok or chat.stopped:
                                return ok
                            plan_text = _last_assistant_text(chat.messages)
                            if parse_marker(plan_text) == "direct":
                                return True
                            continue
                        c.say(f"{c.DIM}  y: execute with {executor_id} · s: same model · n: notes · o: stop · Enter: prompt{c.RESET}")

                # Phase 2: EXECUTE
                report = self._run_executor_once(chat, text, plan_text, executor_id, out=out, round_num=round_num)
                if report["status"] == "stopped":
                    self._record_exec_in_history(chat, executor_id, report)
                    return True

                # Decide whether to return to Planner for REVIEW / RE-PLAN
                want_review = False
                if report["status"] == "hand_back":
                    if round_num >= max_rounds:
                        c.say(f"{c.DIM}[orchestrator: max rounds ({max_rounds}) reached after hand_back]{c.RESET}")
                        self._record_exec_in_history(chat, executor_id, report)
                        return True
                    if self.cfg.auto:
                        want_review = True
                    elif c.UI_HOOK[0] is not None:
                        hb_reason = (report.get("hand_back") or {}).get("reason") or "blocked"
                        action, _ = c.UI_HOOK[0].request_plan_gate(
                            kind="orch_handback", planner_id=planner_id,
                            executor_id=executor_id, reason=hb_reason,
                            hand_back=report.get("hand_back"),
                        )
                        want_review = (action or "").strip().lower() not in ("n", "no", "stop", "o")
                    elif c.TTY:
                        hb_reason = (report.get("hand_back") or {}).get("reason") or "blocked"
                        try:
                            ans = input(
                                f"{c.BOLD}executor handed back ({hb_reason}). "
                                f"Return to {planner_id} to re-plan?{c.RESET} [Y/n] "
                            ).strip().lower()
                        except (EOFError, KeyboardInterrupt):
                            c.say("")
                            self._record_exec_in_history(chat, executor_id, report)
                            return True
                        want_review = ans not in ("n", "no")
                else:
                    if self.cfg.review == "always" and round_num <= max_rounds:
                        want_review = True
                    elif self.cfg.review == "ask" and c.UI_HOOK[0] is not None:
                        action, _ = c.UI_HOOK[0].request_plan_gate(
                            kind="orch_review", planner_id=planner_id,
                            executor_id=executor_id, status=report.get("status"),
                        )
                        want_review = (action or "").strip().lower() in ("y", "yes", "s", "si", "sì")
                    elif self.cfg.review == "ask" and c.TTY:
                        try:
                            ans = input(
                                f"{c.BOLD}review result with {planner_id}?{c.RESET} [y/N] "
                            ).strip().lower()
                        except (EOFError, KeyboardInterrupt):
                            c.say("")
                            self._record_exec_in_history(chat, executor_id, report)
                            return True
                        want_review = ans in ("y", "yes", "s", "si", "sì")

                if not want_review:
                    self._record_exec_in_history(chat, executor_id, report)
                    return report["status"] == "completed"

                # Phase 3: REVIEW / RE-PLAN
                self.phase = "REVIEW"
                self._notify_phase(planner_id)
                self.switch_role(chat, planner_id, self.cfg.planner_think)
                chat.agent.plan = True
                c.say(f"\n  {c.CYAN}▶ orchestrator · review ({planner_id}, round {round_num}/{max_rounds}){c.RESET}")
                review_prompt = _format_report_for_review(report, round_num, max_rounds, executor_id)
                ok = self._run_planner_call(chat, review_prompt, out=out)
                if not ok or chat.stopped:
                    return ok

                review_text = _last_assistant_text(chat.messages)
                marker = parse_marker(review_text)
                if marker == "replan" and round_num < max_rounds:
                    plan_text = review_text
                    continue
                if marker == "replan" and round_num >= max_rounds:
                    c.say(f"{c.DIM}[orchestrator: max rounds ({max_rounds}) reached]{c.RESET}")
                return True

            return True
        finally:
            self.phase = ""
            self._notify_phase("")
            if chat.agent is not None:
                chat.agent.plan = prev_plan
