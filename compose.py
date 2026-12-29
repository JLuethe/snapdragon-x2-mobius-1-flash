"""Assemble the mixed pack from two checked packs without requantizing."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from device import BLOCKS
from fetch import rev


def precision(name, policy):
    if ".mlp." in name:
        return "q4k"
    if policy == "mixed":
        return "q8"
    # Protect the input projections whose results feed both loop passes.
    loop = 4 <= int(name.split(".")[1]) < 16
    inputs = name.endswith(("in_proj_qkv", "in_proj_z", "q_proj", "k_proj", "v_proj"))
    return "q8" if loop and inputs else "q4k"


def compose(base, policy="mixed"):
    if policy not in ("mixed", "turbo"):
        raise ValueError(policy)
    indexes = {}
    for mode in ("q4k", "q8"):
        folder = base / mode
        subprocess.run(["sha256sum", "--check", "SHA256SUMS"], cwd=folder, check=True)
        info = json.loads((folder / "x2.json").read_text())
        if (info["revision"], info["layout"], info["mode"]) != (
            rev,
            "mobius-x2-v1",
            mode,
        ):
            raise ValueError(f"Incompatible pack {mode}")
        indexes[mode] = info["matrices"]
    if len(indexes["q8"]) != 200 or indexes["q8"].keys() != indexes["q4k"].keys():
        raise ValueError("Incompatible matrix lists")
    if (base / policy).exists():
        raise FileExistsError(base / policy)
    with TemporaryDirectory(dir=base) as tmp:
        out = Path(tmp) / policy
        out.mkdir()
        for name in (
            "config.json",
            "decision_config.json",
            "tokenizer.json",
            "readout.safetensors",
            "host.safetensors",
            "LICENSE",
            "NOTICE",
        ):
            shutil.copyfile(base / "q8" / name, out / name)
        matrices = {}
        with (out / "projections.bin").open("wb") as f:
            for name in indexes["q8"]:
                mode = precision(name, policy)
                rows, cols, kind, offset, size = indexes[mode][name]
                _, block, length = BLOCKS[mode]
                if (
                    kind != mode
                    or rows * cols // block * length != size
                    or indexes["q8"][name][:2] != indexes["q4k"][name][:2]
                ):
                    raise ValueError(name)
                with (base / mode / "projections.bin").open("rb") as source:
                    source.seek(offset)
                    data = source.read(size)
                if len(data) != size:
                    raise ValueError("Truncated source")
                matrices[name] = [rows, cols, mode, f.tell(), size]
                f.write(data)
        info.update(mode=policy, matrices=matrices)
        (out / "x2.json").write_text(json.dumps(info, indent=2) + "\n")
        files = sorted(out.iterdir())
        with (out / "SHA256SUMS").open("w") as sums:
            for path in files:
                with path.open("rb") as file:
                    print(
                        hashlib.file_digest(file, "sha256").hexdigest(),
                        path.name,
                        sep="  ",
                        file=sums,
                    )
        out.rename(base / policy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "policy", choices=["mixed", "turbo"], nargs="?", default="mixed"
    )
    compose(Path("local"), parser.parse_args().policy)
