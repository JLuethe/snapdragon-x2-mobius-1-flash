"""Download pinned core files, verifying Git blobs and LFS hashes."""

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path

rev = "4b60ab29d4ad62381f4af3deffca7c731031cc88"
repo = "vllm-sr/mobius-1-flash"
root = Path("local/bf16")


def fetch(entry):
    name = entry["rfilename"]
    if name.startswith("jev/") or not name.endswith(
        (".py", ".safetensors", ".json", ".jinja", "LICENSE", "NOTICE")
    ):
        return
    path = root / name
    if ".." in Path(name).parts or Path(name).is_absolute():
        raise ValueError(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    if not path.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "5",
                "-C",
                "-",
                "-o",
                str(temp),
                f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
            ],
            check=True,
        )
    source = path if path.exists() else temp
    with source.open("rb") as f:
        if "lfs" in entry:
            valid = (
                hashlib.file_digest(f, "sha256").hexdigest() == entry["lfs"]["sha256"]
            )
        else:
            valid = (
                hashlib.sha1(f"blob {entry['size']}\0".encode() + f.read()).hexdigest()
                == entry["blobId"]
            )
    if not valid:
        raise ValueError(f"Invalid download: {source}")
    source.replace(path)
    print(name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--code-only",
        action="store_true",
        help="Get upstream runtime for an existing X2 pack",
    )
    parser.add_argument(
        "--extensions-only",
        action="store_true",
        help="Fetch the six adapters and heads for the pinned model",
    )
    args = parser.parse_args()
    if args.code_only and args.extensions_only:
        parser.error("Choose one download mode")
    data = json.loads(
        subprocess.check_output(
            [
                "curl",
                "-fsSL",
                f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",
            ]
        )
    )
    if data["sha"] != rev:
        raise ValueError("Unexpected revision")
    data["siblings"] = [
        e
        for e in data["siblings"]
        if e["rfilename"].startswith("extensions/") == args.extensions_only
    ]
    if args.code_only:
        data["siblings"] = [
            e
            for e in data["siblings"]
            if e["rfilename"].endswith((".py", "LICENSE", "NOTICE"))
        ]
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, sorted(data["siblings"], key=lambda e: e["size"])))
