"""Unit tests for tools/tune/almond_tune.py (no GPU or server required)."""

import json
import tempfile
import unittest
from pathlib import Path

from tools.tune import almond_tune as at


def _fake_hw(asymmetric: bool = True, amd: bool = True, ram_gib: float = 122.0) -> at.HostHardware:
    gpus = [
        at.GpuInfo(0, "card1", "0x1002" if amd else "0x10de", 24.0, 16, "16.0 GT/s", "gfx1100" if amd else ""),
        at.GpuInfo(1, "card2", "0x1002" if amd else "0x10de", 24.0, 2 if asymmetric else 16, "16.0 GT/s", "gfx1100" if amd else ""),
    ]
    return at.HostHardware(ram_gib, ram_gib - 20.0, 0.0, 12, 24, 2, gpus)


class TestAlmondTune(unittest.TestCase):
    def test_detect_engine(self):
        self.assertEqual(at.detect_engine({"args": ["--glm-pack", "x"]}), "glm")
        self.assertEqual(at.detect_engine({"args": ["--hy4", "-m", "x"]}), "hy4")
        self.assertEqual(at.detect_engine({"args": ["--qwen", "--pack", "x"]}), "qwen")
        self.assertEqual(at.detect_engine({"args": ["--qwen35", "-m", "x"]}), "qwen35")
        self.assertEqual(at.detect_engine({"exe": "build-hip-fused/almond-engine", "args": ["--glimmer", "-m", "x"]}), "glimmer")
        self.assertEqual(at.detect_engine({"exe": "build-hip-fused/almond-engine", "args": ["--mistral", "-m", "x"]}), "mistral")
        self.assertEqual(at.detect_engine({"exe": "build-hip-fused/almond-engine", "args": ["--model", "x"]}), "ds41")

    def test_apply_packs_and_missing_changes(self):
        hw = _fake_hw()
        cfg = {"exe": "build-hip-fused/almond-engine", "args": ["--glm-pack", "m"], "gpu": [0, 1], "env": {}}
        packs = [p for p in at.packs_for_engine("glm") if p.applicable(cfg, hw)[0]]
        self.assertEqual([p.id for p in packs], ["glm-prefill-calc", "glm-rdna3-decode"])
        updated = at.apply_packs_to_cfg(cfg, packs)
        for p in packs:
            self.assertEqual(p.missing_changes(updated), {})
        # Original config was not mutated
        self.assertEqual(cfg["env"], {})

    def test_qwen_ram_lend_and_qwen4_skip(self):
        hw = _fake_hw(ram_gib=122.0)
        q38 = {
            "exe": "build-hip-fused/almond-engine",
            "model_name": "qwen3.8-flash-next",
            "args": ["--qwen", "--resident-budget-gib", "56"],
            "env": {},
        }
        q4 = {
            "exe": "build-qwen4/almond-engine",
            "model_name": "qwen4-35b-a3b",
            "args": ["--qwen"],
            "env": {"ALMOND_HIP_WMMA": "1"},
        }
        ram_pack = [p for p in at.CATALOG if p.id == "qwen-ram-lend"][0]
        self.assertTrue(ram_pack.applicable(q38, hw)[0])
        self.assertFalse(ram_pack.applicable(q4, hw)[0])

        # Audit Qwen4 should NOT warn about ALMOND_HIP_WMMA (only warn on Flash-Next)
        with tempfile.TemporaryDirectory() as td:
            p38 = Path(td) / "q38.json"
            p4 = Path(td) / "q4.json"
            q38_bad = dict(q38, env={"ALMOND_HIP_WMMA": "1"})
            p38.write_text(json.dumps(q38_bad))
            p4.write_text(json.dumps(q4))
            rep38 = at.audit_config(p38, hw)
            rep4 = at.audit_config(p4, hw)
            self.assertTrue(any("ALMOND_HIP_WMMA" in w for w in rep38["anti_pattern_warnings"]))
            self.assertEqual(rep4["anti_pattern_warnings"], [])

    def test_qwen35_mtp_skips_mmvq_rows(self):
        hw = _fake_hw()
        cfg = {"args": ["--qwen35", "--mtp", "3"], "env": {}}
        pack = [p for p in at.CATALOG if p.id == "qwen35-mmvq-rows"][0]
        self.assertFalse(pack.applicable(cfg, hw)[0])

    def test_make_benchmark_cfg_nondestructive(self):
        cfg = {
            "args": ["--qwen", "--expert-profile", "a.bin", "--expert-profile-save", "a.bin"],
            "env": {},
            "fit_max_tokens": True,
            "min_max_tokens": 32768,
            "conversation_dir": "local/slots",
            "model_name": "qwen",
        }
        b = at.make_benchmark_cfg(cfg, "qwen", Path("/tmp/x.log"), 8151)
        self.assertNotIn("--expert-profile-save", b["args"])
        self.assertIn("--expert-profile", b["args"])
        self.assertEqual(at.get_arg_value(b["args"], "--conversation-cache-mib"), "0")
        self.assertFalse(b["fit_max_tokens"])
        self.assertNotIn("conversation_dir", b)
        self.assertEqual(b["port"], 8151)

    def test_audit_log_diagnostics(self):
        qlog = "FileExpertSource: 89 of the prompt path's 4341 lendable slots keep their experts in RAM too\n"
        f = at.audit_log("qwen", {}, qlog)
        self.assertTrue(any("89/4341" in x for x in f))

        glog = "glm prefill: 16384 tokens | ROCm0 10878 ms, ROCm1 23823 ms\nglm mv: ROCm0 dense GEMVs on the original kernels\n"
        fg = at.audit_log("glm", {}, glog)
        self.assertTrue(any("ASYMMETRIC PREFILL" in x for x in fg))
        self.assertTrue(any("original dense GEMV" in x for x in fg))

    def test_summarize_abba_verdict(self):
        b1 = {"short": {"prefill_tps": 60.0, "decode_tps": 30.0}, "18k": {"prefill_tps": 500.0, "decode_tps": 28.0}}
        b2 = {"short": {"prefill_tps": 62.0, "decode_tps": 29.0}, "18k": {"prefill_tps": 504.0, "decode_tps": 29.0}}
        o1 = {"short": {"prefill_tps": 75.0, "decode_tps": 30.0}, "18k": {"prefill_tps": 610.0, "decode_tps": 30.5}}
        o2 = {"short": {"prefill_tps": 76.0, "decode_tps": 29.2}, "18k": {"prefill_tps": 615.0, "decode_tps": 30.0}}
        ok, rows = at.summarize_abba([b1, b2], [o1, o2], ["short", "18k"])
        self.assertTrue(ok)
        self.assertEqual(len(rows), 4)

        # Regression on decode fails verdict
        o_bad = {"short": {"prefill_tps": 75.0, "decode_tps": 25.0}, "18k": {"prefill_tps": 610.0, "decode_tps": 30.0}}
        ok2, _ = at.summarize_abba([b1, b2], [o_bad, o_bad], ["short", "18k"])
        self.assertFalse(ok2)

    def test_tui_smoke(self):
        import asyncio
        from tools.tune import tune_ui

        async def _run():
            app = tune_ui.AlmondTuneApp()
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                tbl = app.query_one("#audit-table")
                self.assertGreater(tbl.row_count, 0)
                await pilot.press("2")
                await pilot.pause()
                self.assertEqual(app.query_one("#tabs").active, "tab-tune")
                await pilot.press("3")
                await pilot.pause()
                self.assertEqual(app.query_one("#tabs").active, "tab-reports")

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
