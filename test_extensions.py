"""Audit recorded outcomes, including wrong predictions, without loading weights."""

import json
import unittest
from pathlib import Path

from validate_extensions import KINDS, iou, passes


class ExtensionTests(unittest.TestCase):
    def test_recorded_outcomes(self):
        rows = list(
            map(json.loads, Path("results/extensions.jsonl").read_text().splitlines())
        )
        self.assertEqual({r["kind"] for r in rows if r["pack"] == "v81"}, set(KINDS))
        self.assertEqual(
            {r["case"] for r in rows if r["kind"] == "verify"},
            {"supported", "contradiction"},
        )
        for row in rows:
            with self.subTest(case=row["case"], pack=row["pack"]):
                self.assertGreater(row["products"], 0)
                self.assertGreater(row["flash"], 0)
                self.assertGreater(row["delta"], 0)
                self.assertNotIn("error", row["result"]["answers"]["answer"])
                self.assertEqual(
                    passes(row["kind"], row["case"], row["result"]), row["passed"]
                )

    def test_box_overlap(self):
        b = {"left": 0, "right": 0.5, "top": 0, "bottom": 0.5}
        self.assertEqual(iou(b, (0, 0, 0.5, 0.5)), 1)
        self.assertEqual(iou(b, (0.5, 0.5, 1, 1)), 0)
        self.assertAlmostEqual(iou(b, (0.25, 0, 0.75, 0.5)), 1 / 3)
