"""Summarize the six short regression requests, without comparing unrelated timings."""

import json
import sys
from pathlib import Path

from check import EXPECTED, values


def summarize(rows, reference):
    if len(rows) != len(EXPECTED):
        raise ValueError("expected exactly one pass")
    right = total = 0
    drift = []
    for i, (row, targets) in enumerate(zip(rows, EXPECTED, strict=True)):
        answers = row["result"]["answers"]
        if row["case"] != i or row["calls"] != 275 or targets.keys() != answers.keys():
            raise ValueError("Unexpected result format or missing projections")
        for key, expected in targets.items():
            label, probs = values(answers[key])
            right += int(label == expected)
            total += 1
            if i == 0:
                _, base = values(reference[key])
                drift.extend(abs(p - base[k]) for k, p in probs.items())
    times = [r["seconds"] for r in rows]
    return {
        "backend": rows[0]["backend"],
        "pack": rows[0]["pack"],
        "device_mlp": rows[0].get("device_mlp", False),
        "correct": right,
        "total": total,
        "first_max_abs_dp": max(drift),
        "upload_and_first_s": times[0],
        "warm_pair_s": times[1],
        "warm_separate_s": times[2] + times[3],
        "six_requests_s": sum(times),
    }


if __name__ == "__main__":
    base = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    reference = json.loads((base / "reference.jsonl").read_text())["result"]["answers"]
    for path in sorted(base.glob("*.jsonl")):
        if path.stem.split("-")[-1] not in ("q4k", "mixed", "q8", "mlp"):
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) == len(EXPECTED):
            print(json.dumps(summarize(rows, reference)))
