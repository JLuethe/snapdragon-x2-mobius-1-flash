"""Validate a four-process transport crossover and summarize medians."""

import json
import statistics
import sys
from pathlib import Path


def compare(paths):
    if len(paths) != 4:
        raise ValueError(
            "Supply four JSONL files in mapped, socket, socket, mapped order"
        )
    first = {True: [], False: []}
    warm = {True: [], False: []}
    reference = None
    for path, mapped in zip(paths, [True, False, False, True], strict=True):
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        if len(rows) != 4:
            raise ValueError(f"Expected four requests per process in {path}")
        for i, row in enumerate(rows):
            if (
                row["backend"],
                row["mapped"],
                row["pack"],
                row["device_mlp"],
                row["case"],
                row["repeat"],
                row["calls"],
            ) != ("htp", mapped, "q4k", True, 0, i, 275):
                raise ValueError(f"Unexpected run parameters in {path}")
            if reference is None:
                reference = row["result"]
            if reference != row["result"]:
                raise ValueError(
                    f"Answer, probability or token count mismatch in {path}"
                )
            (warm if i else first)[mapped].append(row["seconds"])
    for name, times in [("first", first), ("resident", warm)]:
        base = statistics.median(times[False])
        candidate = statistics.median(times[True])
        print(
            f"{name}  n={len(times[True])} per mode  socket={base:.3f}s  mapped={candidate:.3f}s  reduction={100 * (1 - candidate / base):.1f}%"
        )


if __name__ == "__main__":
    compare(sys.argv[1:])
