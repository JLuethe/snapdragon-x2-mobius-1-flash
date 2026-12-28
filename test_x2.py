"""Host-only protocol and validation checks. No model weights required."""

import json
import unittest
from pathlib import Path

from check import EXPECTED, values
from evidence import evidence


class Validation(unittest.TestCase):
    def test_cases(self):
        cases = json.loads(Path("cases.json").read_text())
        self.assertEqual(cases[0], json.loads(Path("example.json").read_text()))
        for case, answers in zip(cases, EXPECTED, strict=True):
            self.assertEqual(set(case["questions"]), set(answers))

    def test_batch_results(self):
        row = json.loads(Path("results/batch.jsonl").read_text())
        labels = {key: values(a)[0] for key, a in row["result"]["answers"].items()}
        self.assertEqual(
            labels,
            {
                "monday": False,
                "friday": True,
                "saturday": False,
                "child": True,
                "parking": False,
                "cash": False,
                "wheelchair": True,
                "fee": "twelve",
            },
        )
        self.assertEqual(row["calls"], 550)

    def test_restored_q8(self):
        reference = json.loads(
            Path("results/htp-q8.jsonl").read_text().splitlines()[0]
        )["result"]
        rows = Path("results/restored.jsonl").read_text().splitlines()
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(json.loads(row)["result"], reference)

    def test_bad_probability(self):
        for p in (float("nan"), float("inf"), 1.01, -0.01):
            with self.assertRaises(ValueError):
                values({"type": "noul", "noul": p})

    def test_order(self):
        cases = json.loads(Path("cases.json").read_text())
        self.assertEqual(cases[0], cases[1])
        self.assertEqual(
            list(cases[0]["questions"]), list(reversed(cases[1]["questions"]))
        )

    def test_coverage(self):
        names = [
            f"layers.{i}.matrix{j}" for i in range(32) for j in range(6 + (i % 4 == 3))
        ]
        lines = [
            f"HTP0 profile-op MUL_MAT|{name} x a -> b|hmx-tiled nhvx 8 cycles 20 end"
            for name in names
            for _ in range(1 + (4 <= int(name.split(".")[1]) < 16))
        ]
        self.assertEqual(evidence(lines, names)["positive_cycle_events"], 275)
        with self.assertRaises(ValueError):
            evidence([lines[1], *lines[1:]], names)
        with self.assertRaises(ValueError):
            evidence([lines[0].replace("cycles 20", "cycles 0"), *lines[1:]], names)


if __name__ == "__main__":
    unittest.main()
