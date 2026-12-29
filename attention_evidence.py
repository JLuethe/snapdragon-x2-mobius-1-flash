"""Check an HTP layer-mode trace for example.json and export only aggregates."""

import collections
import json
import re
import sys
from pathlib import Path


def summarize(lines, matrices):
    ops = collections.Counter()
    kernels = collections.Counter()
    seen = collections.Counter()
    for line in lines:
        if "HTP0 profile-op " not in line:
            continue
        fields = line.split("HTP0 profile-op ")[1].split("|")
        op = fields[0]
        if op == "OPBATCH":
            continue
        if not re.search(r" cycles [1-9]\d* ", line):
            raise ValueError(f"Missing positive cycle counter for {op}")
        ops[op] += 1
        kernel = fields[-2].split()[0]
        if op.startswith("MUL_MAT") or op in ("FLASH_ATTN_EXT", "GATED_DELTA_NET"):
            kernels[kernel] += 1
        if op.startswith("MUL_MAT"):
            seen.update(
                re.findall(r"layers\.\d+\.\w+\.\w+", fields[1].split(" -> ")[0])
            )
    expected = {
        name: 2 if 4 <= int(name.split(".")[1]) < 16 else 1 for name in matrices
    }
    if len(expected) != 200 or seen != expected:
        raise ValueError(
            f"Projection mismatch, {len(seen)} matrices, {sum(seen.values())} calls"
        )
    for name, count in [
        ("FLASH_ATTN_EXT", 11),
        ("GATED_DELTA_NET", 99),
        ("SSM_CONV+SILU", 99),
        ("RMS_NORM+MUL+SWIGLU", 99),
    ]:
        if ops[name] != count:
            raise ValueError(f"Unexpected {name} count {ops[name]}")
    return {
        "matrices": len(seen),
        "projection_products": sum(seen.values()),
        "operations": dict(ops),
        "attention_and_matmul_kernels": dict(kernels),
    }


if __name__ == "__main__":
    matrices = json.loads(Path(sys.argv[1]).read_text())["matrices"]
    with Path(sys.argv[2]).open() as stream:
        print(json.dumps(summarize(stream, matrices), indent=2))
