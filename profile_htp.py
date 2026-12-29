"""Collect per-request wall and HTP counters from one profiled run."""

import collections
import cProfile
import json
import os
import pstats
import re
import sys
from pathlib import Path


def capture():
    import run

    os.environ["MOBIUS_PROFILE"] = "1"
    packed = run.packed

    def instrument(*args, **kwargs):
        model = packed(*args, **kwargs)
        decide = model.decide

        def timed(*a, **kw):
            print("BEGIN", file=sys.stderr, flush=True)
            with cProfile.Profile() as profiler:
                result = decide(*a, **kw)
            stats = pstats.Stats(profiler).stats
            fields = {}
            for (file, _, name), (_, count, _, seconds, _) in stats.items():
                if (Path(file).name, name) in {
                    ("device.py", "exchange"),
                    ("mobius_network.py", "attend"),
                }:
                    fields[name] = {"calls": count, "ms": round(seconds * 1000, 3)}
            print("END", json.dumps(fields), file=sys.stderr, flush=True)
            return result

        model.decide = timed
        return model

    run.packed = instrument
    run.main()


def summarize(log):
    totals = None
    for line in log:
        if line.strip() == "BEGIN":
            totals = collections.Counter()
            masked = 0
        elif totals is not None and "HTP0 profile-op " in line:
            fields = line.split("HTP0 profile-op ")[1].split("|")
            totals[fields[0]] += int(re.search(r"usec (\d+)", fields[-1])[1])
            masked += int(
                fields[0] == "FLASH_ATTN_EXT" and "mobius.masked" in fields[1]
            )
        elif totals is not None and line.startswith("END "):
            if not totals["OPBATCH"]:
                raise ValueError("Missing device batch times")
            yield dict(
                **json.loads(line[4:]),
                masked=masked,
                batch_us=totals.pop("OPBATCH"),
                ops_us=dict(totals),
            )
            totals = None
    if totals is not None:
        raise ValueError("Truncated profile")


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        with open(sys.argv[2]) as log, open(sys.argv[3]) as results:
            for counters, line in zip(summarize(log), results, strict=True):
                row = json.loads(line)
                print(
                    json.dumps(
                        dict(
                            repeat=row["repeat"],
                            case=row["case"],
                            wall_ms=round(row["seconds"] * 1000, 3),
                            **counters,
                        )
                    )
                )
    else:
        capture()
