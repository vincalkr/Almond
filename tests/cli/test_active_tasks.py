#!/usr/bin/env python3
"""Unit tests for pinned active task rows ordering and separator."""

import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools" / "cli")))
import almond_cli as cli  # noqa: E402
import scheduler  # noqa: E402


class TestActiveTasksLines(unittest.TestCase):
    def setUp(self):
        self._orig_todo = list(cli.TODO)
        with cli.JOBS.lock:
            self._orig_jobs = dict(cli.JOBS.jobs)
            cli.JOBS.jobs.clear()
        with cli.SCHEDULE.lock:
            self._orig_sched = dict(cli.SCHEDULE.tasks)
            cli.SCHEDULE.tasks.clear()
        cli.TODO[:] = []

    def tearDown(self):
        cli.TODO[:] = self._orig_todo
        with cli.JOBS.lock:
            cli.JOBS.jobs.clear()
            cli.JOBS.jobs.update(self._orig_jobs)
        with cli.SCHEDULE.lock:
            cli.SCHEDULE.tasks.clear()
            cli.SCHEDULE.tasks.update(self._orig_sched)

    def _add_job(self, jid, cmd):
        with cli.JOBS.lock:
            cli.JOBS.jobs[jid] = {"id": jid, "cmd": cmd, "t0": time.time() - 5, "t1": None}

    def _add_sched(self, tid, prompt):
        with cli.SCHEDULE.lock:
            cli.SCHEDULE.tasks[tid] = {"id": tid, "prompt": prompt, "at": time.time() + 60}

    def _set_todo(self, content):
        cli.TODO[:] = [
            {"content": "done step", "status": "completed"},
            {"content": content, "status": "in_progress"},
        ]

    def test_todo_above_jobs_with_separator(self):
        self._set_todo("Add qwen4-abliterated")
        self._add_job(2, "fetch.sh qwen4")
        rows = [p for p, _ in cli.active_tasks_lines(60)]
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[0].startswith("▸ 1/2: Add qwen4-abliterated"))
        self.assertEqual(rows[1], "─" * 60)
        self.assertTrue(rows[2].startswith("● job 2: fetch.sh qwen4"))

    def test_todo_above_sched_and_jobs_with_single_separator(self):
        self._set_todo("Current step")
        self._add_sched(1, "check status")
        self._add_job(2, "sleep 10")
        rows = [p for p, _ in cli.active_tasks_lines(60)]
        self.assertEqual(len(rows), 4)
        self.assertTrue(rows[0].startswith("▸ 1/2:"))
        self.assertEqual(rows[1], "─" * 60)
        self.assertTrue(rows[2].startswith("⏱ task 1:"))
        self.assertTrue(rows[3].startswith("● job 2:"))

    def test_no_separator_when_only_one_group(self):
        self._add_job(1, "job one")
        self._add_job(2, "job two")
        rows = [p for p, _ in cli.active_tasks_lines(40)]
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0].startswith("● job 1:"))
        self.assertTrue(rows[1].startswith("● job 2:"))

        with cli.JOBS.lock:
            cli.JOBS.jobs.clear()
        self._set_todo("Solo todo")
        rows = [p for p, _ in cli.active_tasks_lines(40)]
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0].startswith("▸ 1/2:"))

    def test_no_separator_when_max_rows_too_small(self):
        self._set_todo("Step")
        self._add_job(1, "cmd")
        rows = [p for p, _ in cli.active_tasks_lines(40, max_rows=2)]
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0].startswith("▸ 1/2:"))
        self.assertTrue(rows[1].startswith("● job 1:"))

    def test_cap_preserves_todo_separator_and_accurate_more_count(self):
        self._set_todo("Step")
        for i in range(1, 6):
            self._add_job(i, f"cmd {i}")
        rows = [p for p, _ in cli.active_tasks_lines(60, max_rows=6)]
        self.assertEqual(len(rows), 6)
        self.assertTrue(rows[0].startswith("▸ 1/2:"))
        self.assertEqual(rows[1], "─" * 60)
        self.assertTrue(rows[2].startswith("● job 1:"))
        self.assertTrue(rows[4].startswith("● job 3:"))
        self.assertIn("+2 more", rows[5])

    def test_compat_wrapper_skips_separator(self):
        self._set_todo("Step")
        self._add_job(2, "cmd")
        plain, _ = cli.active_tasks_line(60)
        self.assertNotIn("─", plain)
        self.assertIn("▸ 1/2: Step", plain)
        self.assertIn("● job 2: cmd", plain)
        self.assertLess(plain.index("▸"), plain.index("● job 2:"))

    def test_job_row_renders_download_progress_bar(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "dl.log"
            log.write_text(
                "get    SC117/repo/UD-Q4_K_XL/Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf (24719 MB, 4 connections)\n"
                "[#dd5766 15GiB/23GiB(67%) CN:4 DL:74MiB ETA:1m43s]\n",
                encoding="utf-8",
            )
            self._set_todo("Download model")
            with cli.JOBS.lock:
                cli.JOBS.jobs[2] = {"id": 2, "cmd": "local/fetch.sh qwen4", "log": log, "t0": time.time() - 60, "t1": None}
            rows = [p for p, _ in cli.active_tasks_lines(140)]
            self.assertEqual(len(rows), 3)
            self.assertTrue(rows[0].startswith("▸ 1/2: Download model"))
            self.assertEqual(rows[1], "─" * 140)
            self.assertIn("[", rows[2])
            self.assertIn("█", rows[2])
            self.assertIn("░", rows[2])
            self.assertIn("67%", rows[2])
            self.assertIn("15GiB/23GiB", rows[2])
            self.assertIn("74MiB/s", rows[2])
            self.assertIn("ETA 1m43s", rows[2])
            self.assertIn("00001-of-00002.gguf", rows[2])
            self.assertLessEqual(len(rows[2]), 140)

            # Narrow terminal still stays within width
            narrow = [p for p, _ in cli.active_tasks_lines(55)]
            self.assertLessEqual(len(narrow[2]), 55)
            self.assertIn("67%", narrow[2])


class TestParseJobProgress(unittest.TestCase):
    def _parse(self, text: str):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "job.log"
            p.write_text(text, encoding="utf-8")
            return scheduler.parse_job_progress(p)

    def test_aria2_progress_and_summary_file(self):
        prog = self._parse(
            " *** Download Progress Summary as of Sat Dec 26 11:35:38 2026 *** \n"
            "===============================================================================\n"
            "[#dd5766 15GiB/23GiB(67%) CN:4 DL:74MiB ETA:1m43s]\n"
            "FILE: /models/Qwen4-00001-of-00002.gguf\n"
            "-------------------------------------------------------------------------------\n"
        )
        self.assertEqual(prog["pct"], 67)
        self.assertEqual(prog["done"], "15GiB")
        self.assertEqual(prog["total"], "23GiB")
        self.assertEqual(prog["speed"], "74MiB/s")
        self.assertEqual(prog["eta"], "1m43s")
        self.assertEqual(prog["label"], "Qwen4-00001-of-00002.gguf")

    def test_aria2_zero_total_and_done_step_ignored(self):
        self.assertIsNone(self._parse("[#dd5766 0B/0B(0%) CN:1]\n"))
        self.assertIsNone(self._parse(
            "[#dd5766 23GiB/23GiB(100%) CN:1 DL:50MiB]\n"
            "(OK):download completed.\n"
        ))
        self.assertIsNone(self._parse(
            "[#dd5766 23GiB/23GiB(100%) CN:1 DL:50MiB]\n"
            "== step 2/2: pack + expert profile\n"
        ))

    def test_tqdm_with_cr_and_ansi(self):
        prog = self._parse(
            "\x1b[2Kmodel.safetensors:  12%|█         | 100M/800M [00:05<00:35, 20.0MB/s]"
            "\rmodel.safetensors:  45%|████▌     | 360M/800M [00:15<00:18, 24.0MB/s]"
        )
        self.assertEqual(prog["pct"], 45)
        self.assertEqual(prog["done"], "360M")
        self.assertEqual(prog["total"], "800M")
        self.assertEqual(prog["speed"], "24.0MB/s")
        self.assertEqual(prog["eta"], "00:18")
        self.assertEqual(prog["label"], "model.safetensors")

    def test_wget_bar_and_dot(self):
        bar = self._parse("archive.tar.gz       42%[=======>           ]  1.23G  50.1MB/s    eta 2m 15s\n")
        self.assertEqual(bar["pct"], 42)
        self.assertEqual(bar["done"], "1.23G")
        self.assertEqual(bar["speed"], "50.1MB/s")
        self.assertEqual(bar["eta"], "2m 15s")
        self.assertEqual(bar["label"], "archive.tar.gz")

        dot = self._parse(" 12345K .......... .......... .......... .......... .......... 45% 50.1M 2m15s\n")
        self.assertEqual(dot["pct"], 45)
        self.assertEqual(dot["done"], "12345K")
        self.assertEqual(dot["speed"], "50.1M/s")
        self.assertEqual(dot["eta"], "2m15s")

    def test_curl_meter_and_hash(self):
        meter = self._parse(
            "  % Total    % Received % Xferd  Average Speed   Time    Time     Time  Current\n"
            " 42 10.5G   42 4.4G    0     0  45.2M      0  0:03:58  0:01:40  0:02:18 52.1M\n"
        )
        self.assertEqual(meter["pct"], 42)
        self.assertEqual(meter["done"], "4.4G")
        self.assertEqual(meter["total"], "10.5G")
        self.assertEqual(meter["speed"], "52.1M/s")
        self.assertEqual(meter["eta"], "0:02:18")

        hashed = self._parse("################                                       28.4%\r")
        self.assertEqual(hashed["pct"], 28)

    def test_middle_truncate(self):
        s = "Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf"
        t = cli._middle_truncate(s, 30)
        self.assertEqual(len(t), 30)
        self.assertIn("…", t)
        self.assertTrue(t.endswith("00002.gguf"))


if __name__ == "__main__":
    unittest.main()
