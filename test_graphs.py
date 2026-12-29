"""Check the recorded HTP traces and paired end-to-end runs."""

import unittest
from pathlib import Path

from compare_graphs import TRIALS, compare, difference, read
from profile_htp import summarize

ROOT = Path("results/graphs")


class GraphTests(unittest.TestCase):
    def test_benchmarks(self):
        for modes in TRIALS:
            self.assertEqual(len(list(compare(ROOT, modes))), len(modes))

    def test_answers(self):
        for mode in ("", "g", "j", "m", "f"):
            for suite, ref in (("cases", "att-layer"), ("transfer", "v81-transfer")):
                control = read(Path("results/attention") / f"{ref}.jsonl")
                rows = read(ROOT / f"{mode}{suite}.jsonl")
                for a, b in zip(control, rows, strict=True):
                    with self.subTest(mode=mode, suite=suite, case=b["case"]):
                        self.assertEqual(b["calls"], 275)
                        size = b["result"]["usage"]["input_tokens"]
                        masked = mode in ("", "j") or (mode == "m" and size <= 320)
                        self.assertEqual(b["joint_calls"], 11 if masked else 0)
                        self.assertEqual(
                            b.get("omitted_notes", 0), 33 if mode == "f" else 0
                        )
                        self.assertEqual(
                            b.get("qkv_calls", 0), 11 if mode in ("g", "j", "m") else 0
                        )
                        shift = difference(a["result"], b["result"])
                        if mode in ("g", "f"):
                            self.assertEqual(shift, 0)

    def test_split(self):
        baseline, final = read(ROOT / "split.jsonl")
        self.assertEqual(baseline["result"], final["result"])
        for row in (baseline, final):
            self.assertEqual((row["calls"], row["omitted_notes"]), (550, 0))

    def test_long_fallback(self):
        (row,) = read(ROOT / "batch.jsonl")
        self.assertEqual((row["joint_calls"], row["calls"]), (0, 550))
        (baseline,) = read(Path("results/attention/v81-batch.jsonl"))
        self.assertEqual(row["result"], baseline["result"])

    def test_profiles(self):
        for name, exchanges, masked in [
            ("base", 99, 0),
            ("joint", 99, 11),
            ("grouped", 77, 0),
            ("merged", 55, 11),
        ]:
            rows = read(ROOT / f"prof-{name}.summary")
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertEqual(row["exchange"]["calls"], exchanges)
                self.assertEqual(row["masked"], masked)
                self.assertEqual(row.get("attend", {}).get("calls", 0), 11 - masked)
                self.assertGreater(row["batch_us"], 0)

    def test_trace_parser(self):
        lines = [
            "BEGIN",
            "HTP0 profile-op OPBATCH|usec 80 cycles 200",
            "HTP0 profile-op FLASH_ATTN_EXT|mobius.masked|usec 71 cycles 180",
            "END {}",
        ]
        (row,) = summarize(lines)
        self.assertEqual(
            row, {"batch_us": 80, "masked": 1, "ops_us": {"FLASH_ATTN_EXT": 71}}
        )
        with self.assertRaises(ValueError):
            list(summarize(lines[:-1]))
