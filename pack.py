"""Build X2 text packs directly from the original BF16 checkpoint."""

import argparse
import ctypes as ct
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from device import BLOCKS, Z
from fetch import rev, root

PREFIX = "model.language_model."
LAYOUTS = ("q4k", "mixed", "q8")


def quantizer():
    lib = ct.CDLL(str(Z / "build/bin/libggml-base.so"))
    quant = lib.ggml_quantize_chunk
    quant.argtypes = [
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int64,
        ct.c_int64,
        ct.c_int64,
        ct.c_void_p,
    ]
    quant.restype = ct.c_size_t
    return quant


def encode(quant, tensor, fmt, pool=None):
    rows, cols = tensor.shape
    kind, block, size = BLOCKS[fmt]
    if cols % block:
        raise ValueError("unaligned matrix")
    dst = torch.empty(rows * cols // block * size, dtype=torch.uint8)
    src = tensor.float().contiguous()

    def chunk(first):
        count = min(256, rows - first)
        return quant(
            kind,
            src[first].data_ptr(),
            dst[first * cols // block * size :].data_ptr(),
            0,
            count,
            cols,
            None,
        )

    n = sum((pool.map if pool else map)(chunk, range(0, rows, 256)))
    if n != dst.numel():
        raise RuntimeError(f"Expected {dst.numel()} bytes, got {n}")
    return memoryview(dst.numpy())


def layout(name, tensor, mode):
    if (
        name.startswith("layers.")
        and name.endswith(".weight")
        and tensor.ndim == 2
        and min(tensor.shape) >= 1024
    ):
        if mode == "mixed":
            return "q4k" if ".mlp." in name else "q8"
        return mode


def convert(mode):
    out = Path("local") / mode
    out.mkdir(parents=True, exist_ok=True)
    (out / "x2.json").unlink(missing_ok=True)
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    host, matrices = {}, {}
    quant = quantizer()
    with ThreadPoolExecutor(4) as pool, (out / "projections.bin").open("wb") as f:
        for shard in sorted(set(index.values())):
            print(shard, flush=True)
            with safe_open(root / shard, framework="pt") as src:
                for key in src.keys():  # noqa: SIM118
                    if not key.startswith(PREFIX):
                        raise ValueError(key)
                    name = key.removeprefix(PREFIX)
                    tensor = src.get_tensor(key)
                    fmt = layout(name, tensor, mode)
                    if not fmt:
                        host[name] = tensor
                        continue
                    data = encode(quant, tensor, fmt, pool)
                    matrices[name.removesuffix(".weight")] = [
                        *tensor.shape,
                        fmt,
                        f.tell(),
                        len(data),
                    ]
                    f.write(data)
    if len(matrices) != 200:
        raise ValueError(f"Unexpected projection count {len(matrices)}")
    save_file(host, out / "host.safetensors")
    for name in [
        "config.json",
        "decision_config.json",
        "tokenizer.json",
        "readout.safetensors",
        "LICENSE",
        "NOTICE",
    ]:
        shutil.copyfile(root / name, out / name)
    manifest = {
        "layout": "mobius-x2-v1",
        "revision": rev,
        "mode": mode,
        "matrices": matrices,
    }
    (out / "x2.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (out / "SHA256SUMS").open("w") as checks:
        for path in sorted(out.iterdir()):
            if path.name != "SHA256SUMS" and path.is_file():
                with path.open("rb") as f:
                    print(
                        hashlib.file_digest(f, "sha256").hexdigest(),
                        path.name,
                        sep="  ",
                        file=checks,
                    )
    print(mode, len(matrices), "device matrices,", len(host), "host tensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=LAYOUTS)
    convert(parser.parse_args().mode)
