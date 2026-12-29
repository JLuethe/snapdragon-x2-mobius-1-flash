"""Replay the small captured tests without loading model weights."""

import json
import unittest
from pathlib import Path

from check import EXPECTED, values
from compose import precision

ROOT = Path("results/attention")


def rows(name):
    return [
        json.loads(line) for line in (ROOT / f"{name}.jsonl").read_text().splitlines()
    ]


class AttentionRegression(unittest.TestCase):
    def test_modes(self):
        for name in [
            "att-flash",
            "att-delta",
            "att-fused",
            "att-block",
            "att-layer",
            "v81-suite",
            "q8-layer",
            "q4k-layer",
            "mixed-layer",
            "turbo-layer",
        ]:
            with self.subTest(name=name):
                for row, expected in zip(rows(name), EXPECTED, strict=True):
                    self.assertEqual(row["flash_calls"], 11)
                    self.assertEqual(
                        row["delta_calls"],
                        0 if name == "att-flash" else 33 * (1 + len(expected)),
                    )
                    self.assertEqual(row["calls"], 275)
                    self.assertEqual(
                        {k: values(a)[0] for k, a in row["result"]["answers"].items()},
                        expected,
                    )

    def test_tile_parity(self):
        for a, b in [("att-layer", "q4k-layer"), ("att-block", "v81-suite")]:
            self.assertEqual(
                [r["result"] for r in rows(a)], [r["result"] for r in rows(b)]
            )

    def test_transfer(self):
        expected = [
            {"monday": False, "bike": False, "transfer": "pine"},
            {"approved": False, "continue": True, "location": "leeds"},
            {"refund": False, "invoice": True, "team": "payments"},
        ]
        for pack in ["v81", "q8", "turbo"]:
            for r, e in zip(rows(pack + "-transfer"), expected, strict=True):
                self.assertEqual(
                    {k: values(a)[0] for k, a in r["result"]["answers"].items()}, e
                )

    def test_precision(self):
        for i in range(32):
            self.assertEqual(
                precision(f"layers.{i}.linear_attn.in_proj_qkv", "turbo"),
                "q8" if 4 <= i < 16 else "q4k",
            )
            self.assertEqual(precision(f"layers.{i}.mlp.gate_proj", "turbo"), "q4k")

    def test_larger_request(self):
        r = rows("v81-batch")[0]
        self.assertEqual(
            (r["calls"], r["flash_calls"], r["delta_calls"]), (550, 11, 297)
        )

        def labels(row):
            return {k: values(a)[0] for k, a in row["result"]["answers"].items()}

        self.assertEqual(
            labels(r), labels(json.loads(Path("results/batch.jsonl").read_text()))
        )


if __name__ == "__main__":
    unittest.main()
