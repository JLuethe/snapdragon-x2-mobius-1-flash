"""Independent numerical checks for the extra Hexagon graphs."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from attention import Attention
from device import Device
from layers import Layers


def compare(name, actual, expected):
    relative = float((actual - expected).norm() / expected.norm())
    print(json.dumps({"name": name, "relative_l2": relative}), flush=True)
    if not relative < 0.015:
        raise ValueError(name)


@torch.inference_mode()
def main():
    torch.manual_seed(2027)
    with (
        Path("local/v81/projections.bin").open("rb") as file,
        Device("htp", file, tiled=True) as dev,
    ):
        ops = Layers(Attention(dev))
        x = torch.randn(43, 4096)
        a = torch.randn(16, 4096) / 64
        b = torch.randn(32, 16) / 4
        w = torch.randn(32, 4096) / 64
        m = SimpleNamespace(weight=w, adapters={"a": (a, b)}, out=32, forward=None)
        product = ops.linear(m)
        base = product(x)
        compare("gate", base, x @ w.T)
        compare("adapter", product(x, "a") - base, (x @ a.T) @ b.T)
        for width in (256, 4096):
            scale = torch.randn(width) * 0.25
            z = x.view(-1, width)
            y = ops.norm(SimpleNamespace(eps=1e-6, weight=scale))(z)
            compare(f"norm-{width}", y, F.rms_norm(z, (width,), 1 + scale, 1e-6))
        q = torch.randn(2, 16, 43, 256)
        k, v = torch.randn(2, 2, 4, 43, 256)
        note = torch.randn(2, 1, 4, 83, 256)
        real = torch.arange(43)[None, :] < torch.tensor([[27], [43]])
        out = ops.attend(q, k, v, note, real)
        for i, n in enumerate([27, 43]):
            keys, values = [
                torch.cat([p, t[i : i + 1, :, :n]], 2).repeat_interleave(4, 1)
                for p, t in zip(note, (k, v), strict=True)
            ]
            scores = (q[i : i + 1, :, :n] @ keys.mT) / 16
            compare(f"question-{n}", out[i : i + 1, :, :n], scores.softmax(-1) @ values)


if __name__ == "__main__":
    main()
