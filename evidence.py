"""Export aggregate counters from one profiled HTP example without paths or addresses."""

import collections
import json
import re
import sys
from pathlib import Path


def evidence(lines, matrices):
    counts = collections.Counter()
    kernels = collections.Counter()
    cycles = 0
    for line in lines:
        if "HTP0 profile-op MUL_MAT|" not in line:
            continue
        name = line.split("MUL_MAT|")[1].split()[0]
        event = re.search(r"\|([^| ]+) nhvx .*?cycles ([1-9]\d*) ", line)
        if not event:
            raise ValueError(f"missing device counters for {name}")
        counts[name] += 1
        kernels[event[1]] += 1
        cycles += int(event[2])
    expected = {
        name: 2 if 4 <= int(name.split(".")[1]) < 16 else 1 for name in matrices
    }
    if len(expected) != 200 or counts != expected:
        raise ValueError(
            f"Unexpected profile coverage: {len(counts)} matrices, {sum(counts.values())} calls"
        )
    return {
        "device": "HTP0",
        "matrices": len(counts),
        "positive_cycle_events": sum(counts.values()),
        "sum_op_cycles": cycles,
        "kernels": dict(kernels),
    }


if __name__ == "__main__":
    manifest = json.loads(Path(sys.argv[1]).read_text())
    with Path(sys.argv[2]).open() as log:
        print(
            json.dumps(
                {"pack": manifest["mode"], **evidence(log, manifest["matrices"])},
                indent=2,
            )
        )
