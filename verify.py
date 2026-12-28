"""Compare device products to FP32 multiplication of the very same decoded blocks."""

import ctypes as ct
import json
import sys
from pathlib import Path

import torch

from device import Device, Z
from pack import encode, quantizer

SHAPES = [(1024, 4096), (4096, 4096), (8192, 4096), (12288, 4096), (4096, 12288)]


def verify(backend, pack=None):
    torch.manual_seed(47)
    lib = ct.CDLL(str(Z / "build/bin/libggml-base.so"))
    quant = quantizer()
    if pack:
        folder = Path("local") / pack
        index = json.loads((folder / "x2.json").read_text())["matrices"]
    with Device(backend) as dev:
        for rows, cols in SHAPES:
            if pack:
                name, entry = next(
                    (k, v) for k, v in index.items() if v[:2] == [rows, cols]
                )
                fmt, offset, length = entry[2:]
                with (folder / "projections.bin").open("rb") as f:
                    f.seek(offset)
                    data = f.read(length)
            for kind in [fmt] if pack else ["q4k", "q8"]:
                if not pack:
                    data = bytes(
                        encode(quant, torch.randn(rows, cols) / cols**0.5, kind)
                    )
                    name = f"{rows}x{cols}-{kind}"
                dequant = (
                    lib.dequantize_row_q4_K
                    if kind == "q4k"
                    else lib.dequantize_row_q8_0
                )
                dequant.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_int64]
                dequant.restype = None
                decoded = torch.empty(rows, cols)
                dequant(data, decoded.data_ptr(), rows * cols)
                for width in (16, 65):
                    x = torch.randn(width, cols)
                    expected = x @ decoded.T
                    y = torch.empty_like(expected)
                    dev.product(
                        name,
                        (rows, cols, kind),
                        width,
                        memoryview(x.numpy()).cast("B"),
                        memoryview(y.numpy()).cast("B"),
                        lambda data=data: data,
                    )
                    rel = ((y - expected).norm() / expected.norm()).item()
                    print(
                        json.dumps(
                            {
                                "device": backend,
                                "matrix": name,
                                "width": width,
                                "relative_l2": rel,
                            }
                        ),
                        flush=True,
                    )
                    if not rel < 0.03:
                        raise ValueError(f"device error {rel}")


if __name__ == "__main__":
    verify(*sys.argv[1:])
