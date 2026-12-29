"""Replay numerical and hardware checks without requiring model weights."""

import json
import unittest
from pathlib import Path

from compare_graphs import difference, read
from validate_extensions import KINDS, passes

ROOT = Path("results/hybrid")


class HybridChecks(unittest.TestCase):
    def test_extension_path(self):
        rows = read(ROOT / "extensions.jsonl")
        self.assertEqual(len(rows), 7)
        self.assertEqual({row["kind"] for row in rows}, set(KINDS))
        for row in rows:
            kind = row["kind"]
            with self.subTest(kind=kind, case=row["case"]):
                for op in ("question", "gate", "norm", "adapter", "mlp"):
                    self.assertGreater(row["htp_layers"][op], 0)
                self.assertEqual(
                    row["vision_graphs"], {"track": 2, "box": 1}.get(kind, 0)
                )
                self.assertNotIn("error", row["result"]["answers"]["answer"])
                self.assertEqual(
                    passes(kind, row["case"], row["result"]), row["passed"]
                )
                self.assertEqual(row["passed"], kind not in ("relation", "track"))

    def test_core(self):
        for trial, control in [("core", "att-layer"), ("transfer", "v81-transfer")]:
            rows = read(ROOT / f"{trial}.jsonl")
            refs = read(Path("results/attention") / f"{control}.jsonl")
            for row, ref in zip(rows, refs, strict=True):
                self.assertGreater(row["htp_layers"]["norm"], 0)
                self.assertEqual(
                    row["htp_layers"]["question"], 11 * len(row["result"]["answers"])
                )
                self.assertLess(difference(ref["result"], row["result"]), 0.05)

    def test_parallel(self):
        rows = read(ROOT / "overlap.jsonl")
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(row["concurrent"] for row in rows), 3)
        for row in rows:
            self.assertTrue(row["exact_match"])
            self.assertEqual(row["overlapping_worker_wait_ms"] > 0, row["concurrent"])
            self.assertEqual((row["npu_exchanges"], row["gpu_exchanges"]), (452, 1))

    def test_numerics(self):
        rows = read(ROOT / "kernels.jsonl")
        self.assertEqual(len(rows), 6)
        self.assertLess(max(row["relative_l2"] for row in rows), 0.001)

    def test_cli(self):
        for r in read(ROOT / "images.jsonl"):
            self.assertTrue(passes("box", "rectangle", r["result"]))
            self.assertEqual(r["vision_graphs"], 1)
        (invoice,) = read(ROOT / "invoice.jsonl")
        self.assertEqual(invoice["result"]["answers"]["number"]["text"], "ZX-4821")
        trace = json.loads((ROOT / "trace.json").read_text())
        self.assertEqual(trace["MUL_MAT+ADD"], invoice["htp_layers"]["adapter"])
        self.assertEqual(trace["FLASH_ATTN_EXT"], invoice["flash_calls"])
