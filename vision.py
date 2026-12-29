"""Adreno vision encoder for the pinned MOBIUS checkpoint."""

import hashlib
import math
import struct
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from device import Device


def parameters(eyes):
    yield eyes.patch_embed["proj"]
    for b in eyes.blocks:
        yield from (
            b.norm1,
            b.attn["qkv"],
            b.attn["proj"],
            b.norm2,
            b.mlp["linear_fc1"],
            b.mlp["linear_fc2"],
        )
    yield from (
        eyes.merger["norm"],
        eyes.merger["linear_fc1"],
        eyes.merger["linear_fc2"],
    )


def pack_vision(eyes):
    path = Path("local/vision-v1.bin")
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            for layer in parameters(eyes):
                for t in (layer.weight, layer.bias):
                    t.detach().to(
                        torch.float32 if t.ndim == 1 else torch.float16
                    ).contiguous().numpy().tofile(f)
        Path(f.name).replace(path)
    with path.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "fcc6948a19ac6b82552c1396149780671baa6a574ca54055c1c5f8b5460cd640"
        ):
            raise ValueError(
                "Unexpected vision pack. Check the pinned BF16 files and regenerate local/vision-v1.bin."
            )
    return path


class Vision:
    def __init__(self, eyes, dev):
        self.eyes = eyes
        self.dev = dev

    def __call__(self, moments):
        outputs = []
        for patches, grid in moments:
            n = len(patches)
            if n > 1024 or n % 4:
                raise ValueError(
                    "Vision graph requires at most 1024 patches per moment"
                )
            cos, sin = self.eyes.turn(grid)
            sin[:, :36].neg_()
            inputs = [
                (patches.float() - self.eyes.mean) / self.eyes.spread,
                self.eyes.where(grid),
                cos,
                sin,
            ]
            slot = torch.frombuffer(self.dev.shared, dtype=torch.float32)
            offset = 0
            for t in inputs:
                slot[offset : offset + t.numel()].view(t.shape).copy_(t)
                offset += t.numel()
            self.dev.sock.sendall(struct.pack("=5i", -10, n, 0, 0, 0))
            self.dev.exchange("vision", None, None)
            self.dev.calls += 1
            outputs.append(slot[: n * 1024].view(n // 4, 4096).to(torch.bfloat16))
        return torch.cat(outputs)


def install_vision(eyes, stack):
    file = stack.enter_context(pack_vision(eyes).open("rb"))
    dev = stack.enter_context(Device("vk", file))
    eyes.forward = Vision(eyes, dev)
    return dev


def fit_grid(height, width):
    """Bound the quadratic attention workspace to 1024 patches, keeping 2x2 groups."""
    if height * width <= 1024 * 16 * 16:
        return height, width
    shrink = math.sqrt(256 / (height * width))
    h = max(1, int(height * shrink))
    w = max(1, int(width * shrink))
    return 32 * h, 32 * w


class LazyVision:
    """Start Vulkan on first media input, leaving text-only requests on HTP."""

    def __init__(self, eyes, stack):
        self.eyes = eyes
        self.stack = stack
        self.dev = None
        size = eyes.size

        def bounded(height, width, least):
            original = size(height, width, least)
            fitted = fit_grid(*original)
            if original != fitted:
                print(
                    f"Adreno vision resize from {original} to {fitted} pixels",
                    file=sys.stderr,
                )
            return fitted

        eyes.size = bounded
        eyes.forward = self

    @property
    def calls(self):
        return self.dev.calls if self.dev else 0

    def __call__(self, moments):
        self.dev = install_vision(self.eyes, self.stack)
        return self.eyes.forward(moments)
