"""Check paired trials of the two-question v81 fixture."""

import json
import statistics
import sys
from pathlib import Path

from check import values

# Groups were measured in separate comparisons, with fresh baseline trials.
TRIALS = (("base", "joint"), ("b", "g", "j"), ("a", "m"), ("c", "f"))
FLAGS = {
    "joint": (0, 11, False),
    "g": (11, 0, False),
    "j": (11, 11, False),
    "m": (11, 11, True),
}


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def difference(control, result):
    if (
        control["usage"] != result["usage"]
        or control["answers"].keys() != result["answers"].keys()
    ):
        raise ValueError("Workload changed")
    errors = []
    for key, item in control["answers"].items():
        expected, p = values(item)
        actual, q = values(result["answers"][key])
        if actual != expected or p.keys() != q.keys():
            raise ValueError(f"Different answer for {key}")
        errors.extend(abs(p[k] - q[k]) for k in p)
    return max(errors)


def compare(folder, names):
    control = None
    for name in names:
        warm = []
        drift = 0
        for trial in (1, 2):
            rows = read(folder / f"{name}{trial}.jsonl")
            for i, r in zip(range(6), rows, strict=True):
                if (
                    r["repeat"],
                    r["case"],
                    r["backend"],
                    r["pack"],
                    r["attention"],
                    r["calls"],
                    r["flash_calls"],
                    r["delta_calls"],
                ) != (i, 0, "htp", "v81", "layer", 275, 11, 99):
                    raise ValueError("Unexpected configuration")
                if (
                    r.get("qkv_calls", 0),
                    r["joint_calls"],
                    r.get("merged", False),
                ) != FLAGS.get(name, (0, 0, False)):
                    raise ValueError("Unexpected graph")
                if r.get("omitted_notes", 0) != (33 if name == "f" else 0):
                    raise ValueError("Unexpected state exports")
                control = control or r["result"]
                drift = max(drift, difference(control, r["result"]))
                if i:
                    warm.append(1000 * r["seconds"])
        yield name, statistics.median(warm), min(warm), max(warm), drift


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results/graphs")
    for trial in TRIALS:
        for name, ms, lo, hi, drift in compare(folder, trial):
            print(
                f"{name:6} {ms:.1f} ms ({lo:.1f}–{hi:.1f}), max probability shift {drift:.6f}"
            )
