"""Time independent text decisions and image encoding on two resident workers."""

import contextlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from attention import Attention
from device import Device
from layers import Layers
from local.bf16 import modeling_mobius as api
from run import packed
from validate_extensions import cases
from vision import install_vision


def trace(dev):
    exchange = dev.exchange
    events = []

    def capture(*args):
        start = time.monotonic_ns()
        exchange(*args)
        events.append((start, time.monotonic_ns()))

    dev.exchange = capture
    return events


def main():
    folder = Path("local/v81")
    with contextlib.ExitStack() as stack:
        file = stack.enter_context((folder / "projections.bin").open("rb"))
        npu = stack.enter_context(Device("htp", file, tiled=True))
        model = packed(folder, api, npu, file, False, extensions=["extract", "box"])
        ops = Attention(npu)
        ops.install(model.network, "fused")
        Layers(ops).install(model.network)
        gpu = install_vision(model.eyes, stack)
        _, req = next(cases(None, "extract"))
        _, photo = next(cases(None, "box"))
        moments = [
            model.eyes.picture(
                photo["assets"][0], model.extensions["box"].enlarge, model.zoom
            )
        ]
        text_events = trace(npu)
        image_events = trace(gpu)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))

        @torch.inference_mode()
        def image():
            return model.eyes(moments)

        control = model.decide(**req)
        reference = image()
        for parallel in (False, True, True, False, False, True):
            text_events.clear()
            image_events.clear()
            start = time.monotonic()
            if parallel:
                task = pool.submit(image)
            answer = model.decide(**req)
            embeddings = task.result() if parallel else image()
            elapsed = time.monotonic() - start
            if control != answer or not torch.equal(reference, embeddings):
                raise RuntimeError("Concurrent output changed")
            overlap = sum(
                max(0, min(b, d) - max(a, c))
                for a, b in text_events
                for c, d in image_events
            )
            print(
                json.dumps(
                    {
                        "concurrent": parallel,
                        "seconds": elapsed,
                        "overlapping_worker_wait_ms": overlap / 1e6,
                        "npu_exchanges": len(text_events),
                        "gpu_exchanges": len(image_events),
                        "exact_match": True,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
