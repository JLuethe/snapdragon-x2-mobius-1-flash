"""Force two question batches and verify that final-only preserves document notes."""

import contextlib
import io
import json
import sys
from unittest.mock import patch

import run


def validate():
    original = run.packed

    def split(*args, **kwargs):
        model = original(*args, **kwargs)
        model.look = 1
        return model

    results = []
    for extra in ([], ["--final-only"]):
        output = io.StringIO()
        args = ["run.py", "htp", "example.json", "--fast", *extra]
        with (
            patch.object(run, "packed", split),
            patch.object(sys, "argv", args),
            contextlib.redirect_stdout(output),
        ):
            run.main()
        row = json.loads(output.getvalue())
        if row["calls"] != 550 or row["omitted_notes"] != 0:
            raise ValueError("Expected two passes with retained notes")
        results.append(row["result"])
        print(json.dumps(row))
    if results[0] != results[1]:
        raise ValueError("Split answers changed")


if __name__ == "__main__":
    validate()
