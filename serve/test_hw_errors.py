import os
import subprocess
import tempfile
import unittest

from serve import hw_errors as he
from tools.cli import monitor_tui


class Classify(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(he.classify("kernel: amdgpu 0000:03:00.0: amdgpu: ring gfx_0.0.0 timeout, signaled seq=1"), "gpu")
        self.assertEqual(he.classify("kernel: amdgpu 0000:03:00.0: amdgpu: GPU reset begin!"), "gpu")
        self.assertEqual(he.classify("kernel: mce: [Hardware Error]: CPU 3: Machine Check: 0 Bank 5"), "cpu")
        self.assertEqual(he.classify("kernel: EDAC MC0: 1 CE memory read error on CPU_SrcID#0"), "ram")
        self.assertEqual(he.classify("kernel: nvme nvme0: I/O 12 QID 3 timeout, aborting"), "disk")
        self.assertEqual(he.classify("kernel: blk_update_request: I/O error, dev nvme0n1, sector 42"), "disk")
        self.assertIsNone(he.classify("kernel: audit: type=1107 apparmor=DENIED"))
        self.assertIsNone(he.classify("kernel: amdgpu 0000:03:00.0: amdgpu: SMU is initialized successfully!"))


class Reading(unittest.TestCase):
    def test_counts_from_the_cursor_on(self):
        calls, outs = [], ["-- cursor: c0\n",
                           "x kernel: amdgpu: GPU reset begin!\nx kernel: hello\nx kernel: nvme nvme0: I/O 1 QID 2 timeout\n"
                           "-- cursor: c1\n"]

        def run(cmd, **kw):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, outs.pop(0), "")
        e = he.HwErrors(run=run, start=False)
        e.journal = True
        e._read()
        self.assertIn("--after-cursor", calls[-1])
        self.assertEqual(calls[-1][calls[-1].index("--after-cursor") + 1], "c0")
        s = e.snapshot()
        self.assertEqual(s["kernel"], {"gpu": 1, "cpu": 0, "ram": 0, "disk": 1})
        self.assertEqual([x["kind"] for x in s["last"]], ["gpu", "disk"])
        self.assertEqual(e.cursor, "c1")

    def test_unreadable_journal_is_none_not_zero(self):
        def run(cmd, **kw):
            return subprocess.CompletedProcess(cmd, 1, "", "No journal files were opened due to insufficient permissions.")
        e = he.HwErrors(run=run, start=False)
        e.journal = True
        e._read()
        s = e.snapshot()
        self.assertIsNone(s["kernel"]["gpu"])
        self.assertIn("insufficient", s["journal_error"])

    def test_amdgpu_od_skips_igpu(self):
        with tempfile.TemporaryDirectory() as td:
            d1 = os.path.join(td, "card1", "device")
            d3 = os.path.join(td, "card3", "device")
            os.makedirs(d1)
            os.makedirs(d3)
            with open(os.path.join(d1, "pp_od_clk_voltage"), "w") as fh:
                fh.write(
                    "OD_SCLK:\n0: 500Mhz\n1: 3000Mhz\nOD_MCLK:\n0: 97Mhz\n1: 1300MHz\n"
                    "OD_RANGE:\nSCLK: 500Mhz 5000Mhz\nOD_VDDGFX_OFFSET:\n-150mV\n"
                )
            with open(os.path.join(d3, "pp_od_clk_voltage"), "w") as fh:
                fh.write(
                    "OD_SCLK:\n0: 600Mhz\n1: 2200Mhz\nOD_RANGE:\nSCLK: 600Mhz 2200Mhz\n"
                )
            od = he.amdgpu_od(td)
            self.assertEqual(od, {"card1": {"sclk_max_mhz": 3000, "mclk_max_mhz": 1300, "vddgfx_offset_mv": -150}})


class MonitorErrors(unittest.TestCase):
    def test_errors_text_shows_uv_and_drafter_collapse(self):
        err = {
            "kernel": {"gpu": 0, "cpu": 0, "ram": 0, "disk": 0},
            "nan": 3,
            "ecc_ram": None,
            "ecc_vram": None,
            "gpu_od": {
                "card1": {"sclk_max_mhz": 3000, "mclk_max_mhz": 1300, "vddgfx_offset_mv": -150},
                "card2": {"sclk_max_mhz": 3000, "mclk_max_mhz": 1300, "vddgfx_offset_mv": 0},
            },
        }
        reqs = [
            {"drafts_offered": 945, "drafts_accepted": 0},
            {"drafts_offered": 600, "drafts_accepted": 0},
            {"drafts_offered": 400, "drafts_accepted": 49},
        ]
        txt = monitor_tui.errors_text(err, reqs)
        self.assertIn("NaN / inf  [b red]3[/]", txt)
        self.assertIn("card1: -150 mV 3000/1300 (UV)", txt)
        self.assertIn("\n           [dim]card2:    0 mV 3000/1300[/]", txt)
        self.assertIn("0/945 (2 reqs)", txt)
        self.assertIn("NaN", txt)

        err["nan"] = 0
        err["gpu_od"]["card1"]["vddgfx_offset_mv"] = 0
        txt_ok = monitor_tui.errors_text(err, [{"drafts_offered": 400, "drafts_accepted": 49}])
        self.assertIn("NaN / inf  [green]0[/]", txt_ok)
        self.assertIn("Disk / SSD", txt_ok)
        self.assertIn("0 mV", txt_ok)
        self.assertNotIn("(UV)", txt_ok)
        self.assertNotIn("drafter", txt_ok)

    def test_bytes_and_rate_units(self):
        self.assertEqual(monitor_tui._bytes(None), "-")
        self.assertEqual(monitor_tui._bytes(0), "0 B")
        self.assertEqual(monitor_tui._bytes(512), "512 B")
        self.assertEqual(monitor_tui._bytes(84200), "84.2 KB")
        self.assertEqual(monitor_tui._bytes(123.4e6), "123 MB")
        self.assertEqual(monitor_tui._bytes(1400e6), "1.4 GB")
        self.assertEqual(monitor_tui._rate(0), "0 B/s")
        self.assertEqual(monitor_tui._rate(0.5), "500 KB/s")
        self.assertEqual(monitor_tui._rate(29.8), "29.8 MB/s")
        self.assertEqual(monitor_tui._rate(1400), "1.4 GB/s")


if __name__ == "__main__":
    unittest.main()
