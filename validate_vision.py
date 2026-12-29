import contextlib
import json
import time

import torch
from PIL import Image, ImageDraw

from fetch import root
from local.bf16 import modeling_mobius as api
from vision import install_vision


@torch.inference_mode()
def main():
    eyes = api.eyes(
        root,
        json.loads((root / "config.json").read_text()),
        torch.device("cpu"),
        torch.bfloat16,
    )
    img = Image.new("RGB", (192, 128), "white")
    ImageDraw.Draw(img).rectangle((48, 32, 143, 95), fill="red")
    moments = [eyes.picture(img)]
    reference = eyes.forward
    with contextlib.ExitStack() as stack:
        install_vision(eyes, stack)
        first = None
        for _ in range(2):
            t = time.monotonic()
            out = eyes(moments).float()
            elapsed = time.monotonic() - t
            if first is not None and not torch.equal(first, out):
                raise ValueError("Repeated Vulkan encodings changed")
            first = out
            print("Vulkan", elapsed, out.shape, out.norm().item(), flush=True)
        t = time.monotonic()
        ref = reference(moments).float()
        print("reference", time.monotonic() - t, ref.norm().item(), flush=True)
        error = float((out - ref).norm() / ref.norm())
        cosine = float(
            torch.nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0)
        )
        print("relative L2", error, "cosine", cosine)
        if not (error < 0.1 and cosine > 0.995):
            raise ValueError("Vision smoke check failed")


if __name__ == "__main__":
    main()
