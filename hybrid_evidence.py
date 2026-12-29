"""Summarize positive-cycle kernel events in the --hybrid invoice trace."""

import collections
import json
import re
import sys


def summarize(lines):
    ops = collections.Counter()
    for line in lines:
        if "HTP0 profile-op " not in line:
            continue
        fields = line.split("HTP0 profile-op ")[1].split("|")
        if not re.search(r" cycles [1-9]\d* ", fields[-1]):
            raise ValueError("Missing device cycles")
        op = fields[0]
        if op == "OPBATCH":
            continue
        if op in ("MUL_MAT_NX", "MUL_MAT+ADD") and "mobius.lora.down" not in fields[1]:
            raise ValueError("Missing low-rank factor")
        ops[op] += 1
    for op, count in {
        "MUL_MAT_NX": 341,
        "MUL_MAT+ADD": 341,
        "SWIGLU": 44,
        "RMS_NORM+MUL": 111,
        "FLASH_ATTN_EXT": 22,
        "GATED_DELTA_NET": 66,
    }.items():
        if ops[op] != count:
            raise ValueError((op, ops[op], count))
    return dict(ops)


if __name__ == "__main__":
    with open(sys.argv[1]) as log:
        print(json.dumps(summarize(log), indent=2))
