"""Synthetic acquisition fixtures; no CUDA, profiler or GPU required."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import counters as c


class CounterImport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.capture = dict(batch=32, block=8, layout="contiguous", format="fp16", rep=1,
                            cache_control="none", exit_code=0,
                            argv=["ncu", "--replay-mode", "kernel", "--cache-control", "none",
                                  "--launch-skip", "1", "--launch-count", "1", "--metrics",
                                  ",".join(c.METRICS), "--export", "profile", "./kv-gather", "--benchmark"])
        self.save_capture()
        records = [dict(zip(c.FIELDS, key), tokens=key[0]*512, correct=True) for key in c.ORDER]
        self.write("application.jsonl", "\n".join(map(json.dumps, records)))
        self.write("profiler.log", "==PROF== Profiling gather: 2 passes\n")
        self.header = ["Kernel Name", "Grid Size", "Block Size", *c.METRICS]
        self.units = ["", "", "", "byte", "byte", "sector", "sector"]
        self.values = ["void gather<false>(View, unsigned int)", "(16384, 1, 1)", "(128, 1, 1)",
                       "16,384", "32,768", "30", "10"]
        self.csv()

    def write(self, name, value):
        (self.folder / name).write_text(value, encoding="utf-8")

    def save_capture(self):
        self.write("capture.json", json.dumps(self.capture))

    def csv(self, copies=1):
        with (self.folder / "profile.csv").open("w", newline="") as stream:
            csv.writer(stream).writerows([self.header, self.units] + [self.values]*copies)

    def test_replayed_launch_counted_once(self):
        r = c.derive(self.folder)
        self.assertEqual((r["status"], r["dram_bytes_per_row"], r["l2_sector_hit_fraction"]),
                         ("measured", 3, .75))
        self.csv(2)
        with self.assertRaises(ValueError):
            c.derive(self.folder)

    def test_missing_and_zero(self):
        self.header.pop(3)
        self.units.pop(3)
        self.values.pop(3)
        self.values[3:] = ["0", "0", "0"]
        self.csv()
        r = c.derive(self.folder)
        self.assertEqual(r["status"], "missing_counters")
        self.assertIsNone(r["dram_bytes_per_row"])
        self.assertEqual(r["counters"][c.WRITE], 0)
        self.assertIsNone(r["l2_sector_hit_fraction"])

    def test_denied(self):
        self.write("profiler.log", "==ERROR== ERR_NVGPUCTRPERM")
        self.write("profile.csv", "")
        self.write("application.jsonl", "")
        self.capture["exit_code"] = 1
        self.save_capture()
        result = c.derive(self.folder)
        self.assertEqual(result["status"], "access_denied")
        self.assertIsNone(result["dram_bytes_per_row"])

    def test_wrong_layout_same_geometry(self):
        self.capture["layout"] = "scattered"
        self.save_capture()
        with self.assertRaisesRegex(ValueError, "command"):
            c.derive(self.folder)

    def test_wrong_kernel_and_geometry(self):
        for column, invalid in [(0, "gather<true>(View, unsigned int)"), (1, "(65536, 1, 1)")]:
            original = self.values[column]
            self.values[column] = invalid
            self.csv()
            with self.assertRaises(ValueError):
                c.derive(self.folder)
            self.values[column] = original

    def test_int4(self):
        self.capture["format"] = "int4"
        self.capture["argv"][6] = "10"
        self.save_capture()
        self.values[0] = "gather<true>(View, unsigned int)"
        self.csv()
        self.assertEqual(c.derive(self.folder)["ordinal"], 10)

    def test_bad_unit_and_incomplete_correctness(self):
        self.units[3] = "Kbyte"
        self.csv()
        with self.assertRaises(ValueError):
            c.derive(self.folder)
        self.write("application.jsonl", "")
        with self.assertRaisesRegex(ValueError, "correctness"):
            c.derive(self.folder)

    def test_cli_detects_changed_evidence(self):
        cmd = [sys.executable, c.__file__]
        for op in ("import", "verify"):
            subprocess.run(cmd + [op, str(self.folder)], check=True, capture_output=True)
        self.write("profiler.log", "changed")
        r = subprocess.run(cmd + ["verify", str(self.folder)], capture_output=True)
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
