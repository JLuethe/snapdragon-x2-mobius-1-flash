"""Produce an optional, standalone X2 v81 text pack from the Q4_K pack."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from device import BLOCKS, Z
from fetch import rev


def main():
    src = Path("local/q4k")
    dest = Path("local/v81")
    if dest.exists():
        raise FileExistsError(dest)
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=src, check=True)
    info = json.loads((src / "x2.json").read_text())
    if (info["mode"], info["revision"], len(info["matrices"])) != ("q4k", rev, 200):
        raise ValueError("Expected the pinned Q4_K pack")
    with TemporaryDirectory(dir="local") as temp:
        out = Path(temp)
        lines = [
            f"{d} {rows} {BLOCKS[fmt][0]} {offset} {size}\n"
            for rows, d, fmt, offset, size in info["matrices"].values()
        ]
        result = subprocess.run(
            ["local/tile", src / "projections.bin", out / "projections.bin"],
            env=dict(os.environ, LD_LIBRARY_PATH=str(Z / "build/bin")),
            input="".join(lines),
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
        for entry, line in zip(
            info["matrices"].values(), result.stdout.splitlines(), strict=True
        ):
            entry[3:] = map(int, line.split())
        info.update(mode="v81", layout="mobius-htp-v81-v1")
        (out / "x2.json").write_text(json.dumps(info, indent=2) + "\n")
        for name in [
            "host.safetensors",
            "readout.safetensors",
            "config.json",
            "decision_config.json",
            "tokenizer.json",
            "LICENSE",
            "NOTICE",
        ]:
            shutil.copyfile(src / name, out / name)
        files = sorted(out.iterdir())
        with (out / "SHA256SUMS").open("w") as f:
            for path in files:
                with path.open("rb") as data:
                    print(
                        hashlib.file_digest(data, "sha256").hexdigest(),
                        path.name,
                        sep="  ",
                        file=f,
                    )
        out.rename(dest)


if __name__ == "__main__":
    main()
