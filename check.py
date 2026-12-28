"""Check the synthetic cases and compare probabilities to the two-question control."""

import json
import math
import sys
from pathlib import Path

EXPECTED = [{"fix": True, "platform": "linux"}] * 2 + [
    {"fix": True},
    {"platform": "linux"},
    {"refund": True, "late": False, "team": "returns", "condition": "2"},
    {"budget": False, "minutes": True, "remote": False, "day": "tue"},
]


def values(a):
    if a["type"] == "noul":
        p = a["noul"]
        probs = {"yes": p, "no": 1 - p}
        label = p > 0.5
    else:
        probs = a["probabilities"]
        label = max(probs, key=probs.get)
        if a["type"] == "choice" and label != a["choice"]:
            raise ValueError("wrong choice")
    if not all(0 <= x <= 1 for x in probs.values()) or not math.isclose(
        sum(probs.values()), 1, abs_tol=1e-6
    ):
        raise ValueError(probs)
    return label, probs


def check(path, reference):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if not rows or len(rows) % len(EXPECTED):
        raise ValueError("incomplete suite")
    errors = []
    drift = []
    total = 0
    for i, row in enumerate(rows):
        repeat, case = divmod(i, len(EXPECTED))
        if (row["repeat"], row["case"]) != (repeat, case) or row["calls"] != 275:
            raise ValueError((i, row["calls"]))
        answers = row["result"]["answers"]
        if set(answers) != set(EXPECTED[case]):
            raise ValueError(answers)
        for key, expected in EXPECTED[case].items():
            label, p = values(answers[key])
            if label != expected:
                errors.append((i, key, label))
            total += 1
            if case == 0:
                _, base = values(reference[key])
                drift.extend(abs(p[k] - base[k]) for k in base)
    print(
        path,
        total - len(errors),
        "/",
        total,
        "max |Δp| on first fixture",
        max(drift),
        "mismatches",
        errors,
    )
    return not errors


if __name__ == "__main__":
    ref = json.loads(Path(sys.argv[1]).read_text())["result"]["answers"]
    passed = [check(p, ref) for p in sys.argv[2:]]
    sys.exit(0 if all(passed) and passed else 1)
