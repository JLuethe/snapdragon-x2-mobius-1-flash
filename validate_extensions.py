"""Smoke tests of the pinned extension heads on the v81 hybrid runtime."""

import argparse
import contextlib
import json
import tempfile
import time
import traceback
from pathlib import Path

KINDS = ("extract", "span", "verify", "relation", "box", "track")


def cases(folder, kind):
    if kind == "extract":
        yield (
            "invoice",
            {
                "state": "Invoice number: ZX-4821. Payment is due Friday.",
                "questions": {
                    "answer": {
                        "type": kind,
                        "instructions": "What is the invoice number?",
                        "value": "text",
                    }
                },
            },
        )
    if kind == "span":
        yield (
            "person",
            {
                "state": "Alice Carter moved to Paris.",
                "questions": {
                    "answer": {
                        "type": kind,
                        "instructions": "Find the names of people.",
                        "criteria": {"person": "A person's full name"},
                    }
                },
            },
        )
    if kind == "verify":
        for case, city in (("supported", "Paris"), ("contradiction", "Madrid")):
            yield (
                case,
                {
                    "state": {
                        "context": "The conference took place in Paris.",
                        "answer": f"The conference took place in {city}.",
                    },
                    "roles": {"context": "context", "answer": "answer"},
                    "questions": {"answer": {"type": kind}},
                },
            )
    if kind == "relation":
        yield (
            "capital",
            {
                "state": "Paris is the capital of France.",
                "questions": {
                    "answer": {"type": kind, "head": "Paris", "tail": "France"}
                },
            },
        )
    if kind == "box":
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (192, 128), "white")
        ImageDraw.Draw(image).rectangle((48, 32, 143, 95), fill="red")
        yield (
            "rectangle",
            {
                "state": "Locate the shape.",
                "assets": [image],
                "questions": {
                    "answer": {"type": kind, "instructions": "The red rectangle"}
                },
            },
        )
    if kind == "track":
        import cv2
        import numpy as np

        path = str(folder / "square.mp4")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 8, (192, 128))
        if not writer.isOpened():
            raise RuntimeError("Video encoder unavailable")
        try:
            for i in range(16):
                frame = np.full((128, 192, 3), 255, dtype=np.uint8)
                left = 24 + 6 * i
                frame[40:88, left : left + 48] = (0, 0, 255)
                writer.write(frame)
        finally:
            writer.release()
        yield (
            "movement",
            {
                "state": "Locate the shape.",
                "assets": [path],
                "questions": {
                    "answer": {
                        "type": kind,
                        "instructions": "The red square",
                        "rate": 1,
                    }
                },
            },
        )


def iou(box, target):
    left, top, right, bottom = target
    w = max(0, min(box["right"], right) - max(box["left"], left))
    h = max(0, min(box["bottom"], bottom) - max(box["top"], top))
    area = (box["right"] - box["left"]) * (box["bottom"] - box["top"])
    return w * h / (area + (right - left) * (bottom - top) - w * h)


def passes(kind, case, result):
    a = result["answers"]["answer"]
    if "error" in a or a.get("type") != kind:
        return False
    if kind == "extract":
        return a["text"] == "ZX-4821" and a["found"] >= 0.5
    if kind == "span":
        return any(
            m["label"] == "person" and m["text"] == "Alice Carter"
            for m in result["spans"]["answer"]
        )
    if kind == "verify":
        return (a["noul"] >= 0.5) == (case == "supported")
    if kind == "relation":
        return a["relation"] == "capital_of"
    if kind == "box":
        return iou(a["box"], (0.25, 0.25, 0.75, 0.75)) >= 0.5
    if kind == "track":
        moments = a["track"]
        if len(moments) < 2 or moments[-1]["box"]["left"] <= moments[0]["box"]["left"]:
            return False
        for m in moments:
            x = (24 + 6 * min(15, round(m["time"] * 8))) / 192
            if (
                m["visible"] < 0.5
                or iou(m["box"], (x, 40 / 128, x + 0.25, 88 / 128)) < 0.5
            ):
                return False
        return True
    raise ValueError(kind)


def main():
    from attention import Attention
    from device import Device
    from local.bf16 import modeling_mobius as api
    from run import packed

    parser = argparse.ArgumentParser()
    parser.add_argument("kinds", nargs="*")
    parser.add_argument("--pack", choices=["q4k", "v81", "q8"], default="v81")
    parser.add_argument("--gpu-vision", action="store_true")
    parser.add_argument("--npu-layers", action="store_true")
    args = parser.parse_args()
    kinds = args.kinds or KINDS
    if set(kinds) - set(KINDS):
        parser.error("Unknown extension")
    folder = Path("local") / args.pack
    failed = False
    with (
        contextlib.ExitStack() as stack,
        tempfile.TemporaryDirectory() as tmp,
        (folder / "projections.bin").open("rb") as file,
        Device("htp", file, tiled=args.pack == "v81") as dev,
    ):
        model = packed(folder, api, dev, file, False, extensions=kinds)
        ops = Attention(dev)
        # Bypassing individual Linear.forward methods also bypasses their LoRA
        # factors. Keep those methods and fuse only the recurrence inside them.
        ops.install(model.network, "fused")
        gpu = extra = None
        if args.gpu_vision and set(kinds).intersection({"box", "track"}):
            from vision import install_vision

            gpu = install_vision(model.eyes, stack)
        if args.npu_layers:
            from layers import Layers

            extra = Layers(ops)
            extra.install(model.network)
        for kind in kinds:
            try:
                for case, request in cases(Path(tmp), kind):
                    before = dev.calls
                    if extra:
                        extra.reset()
                    gpu_before = gpu.calls if gpu else 0
                    ops.flash_calls = ops.delta_calls = 0
                    start = time.monotonic()
                    result = model.decide(**request)
                    seconds = time.monotonic() - start
                    ok = dev.calls > before and passes(kind, case, result)
                    failed |= not ok
                    print(
                        json.dumps(
                            {
                                "kind": kind,
                                "case": case,
                                "pack": args.pack,
                                "seconds": seconds,
                                "products": dev.calls - before,
                                "flash": ops.flash_calls,
                                "delta": ops.delta_calls,
                                "vision_graphs": gpu.calls - gpu_before if gpu else 0,
                                "htp_layers": extra.counts if extra else {},
                                "passed": ok,
                                "result": result,
                            },
                            allow_nan=False,
                        ),
                        flush=True,
                    )
            except (
                ImportError,
                RuntimeError,
                ValueError,
                OSError,
                KeyError,
                TypeError,
            ):
                failed = True
                traceback.print_exc()
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
