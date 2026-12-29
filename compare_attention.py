"""Compare interleaved Q4_K runs of example.json and check label drift."""

import json
import statistics
import sys
from pathlib import Path

from check import values


def compare(folder):
    groups = {"block": [], "host": []}
    baseline = None
    maximum = 0
    for name in ("host1", "host2", "block1", "block2"):
        mode = name[:-1]
        rows = [
            json.loads(x)
            for x in (folder / f"timing-{name}.jsonl").read_text().splitlines()
        ]
        if len(rows) != 6:
            raise ValueError(name)
        for i, r in enumerate(rows):
            if (
                r["attention"],
                r["device_mlp"],
                r["mapped"],
                r["pack"],
                r["backend"],
                r["repeat"],
                r["case"],
                r["calls"],
            ) != (mode, True, True, "q4k", "htp", i, 0, 275):
                raise ValueError("Run configuration mismatch")
            if (r["flash_calls"], r["delta_calls"]) != (
                (11, 99) if mode == "block" else (0, 0)
            ):
                raise ValueError("Missing attention calls")
            baseline = baseline or r["result"]
            result = r["result"]
            if (
                result["usage"] != baseline["usage"]
                or result["answers"].keys() != baseline["answers"].keys()
            ):
                raise ValueError("Changed workload")
            for key, answer in result["answers"].items():
                label, p = values(answer)
                ref, q = values(baseline["answers"][key])
                if label != ref or p.keys() != q.keys():
                    raise ValueError("Changed label or choices")
                maximum = max(maximum, max(abs(p[k] - q[k]) for k in p))
        groups[mode].append([r["seconds"] for r in rows])
    for mode, times in groups.items():
        first = statistics.median(t[0] for t in times)
        warm = [s for t in times for s in t[1:]]
        print(
            mode,
            "first median",
            round(first, 4),
            "warm median",
            round(statistics.median(warm), 4),
            "range",
            round(min(warm), 4),
            round(max(warm), 4),
        )
    print("Maximum absolute probability change", maximum)


if __name__ == "__main__":
    compare(Path(sys.argv[1] if len(sys.argv) > 1 else "results/attention"))
