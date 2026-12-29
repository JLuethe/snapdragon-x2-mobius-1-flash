"""Local text-only MOBIUS decision runner. JSON input, JSON Lines output."""

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from device import BLOCKS, Device
from fetch import rev, root
from pack import LAYOUTS


def dispatch(device, x, rows, submit):
    """Use one synchronous activation slot. Copy the answer out before reusing it."""
    result = torch.empty(len(x), rows, dtype=x.dtype)
    for part, dest in zip(x.split(512), result.split(512), strict=True):
        if device.shared is None:
            src = part.float().contiguous()
            out = torch.empty(dest.shape, dtype=torch.float32)
        else:
            slot = torch.frombuffer(
                device.shared,
                dtype=torch.float32,
                count=max(part.numel(), dest.numel()),
            )
            src = slot[: part.numel()].view(part.shape)
            out = slot[: dest.numel()].view(dest.shape)
            src.copy_(part)
        submit(
            len(part),
            memoryview(src.numpy()).cast("B"),
            memoryview(out.numpy()).cast("B"),
        )
        dest.copy_(out)
    return result


class Projection:
    """Callable bound to one resident matrix. Only activations move on reuse."""

    def __init__(self, device, file, name, entry):
        self.device, self.file, self.name = device, file, name
        self.spec = entry[:3]
        self.offset, self.size = entry[3:]

    def weights(self):
        if self.device.shared is not None:
            return self.offset
        self.file.seek(self.offset)
        return self.file.read(self.size)

    def __call__(self, x, read=None):
        rows, cols, _ = self.spec
        if x.ndim != 2 or x.size(1) != cols:
            raise ValueError(self.name)

        def submit(width, inputs, output):
            self.device.product(
                self.name, self.spec, width, inputs, output, self.weights
            )

        return dispatch(self.device, x, rows, submit)


class DeviceMLP:
    """One device graph for gate, up, SwiGLU and down, with no host intermediate."""

    def __init__(self, mlp):
        self.parts = [mlp.gate_proj.product, mlp.up_proj.product, mlp.down_proj.product]

    def __call__(self, x, adapter=None):
        if adapter is not None:
            raise ValueError("MLP adapters unsupported")
        device = self.parts[0].device

        def submit(width, inputs, output):
            device.mlp(self.parts, width, inputs, output)

        return dispatch(device, x, 4096, submit)


def packed(folder, api, device, file, device_mlp):
    info = json.loads((folder / "x2.json").read_text())
    matrices = info["matrices"]
    if (
        info["layout"] != "mobius-x2-v1"
        or info["revision"] != rev
        or len(matrices) != 200
    ):
        raise ValueError("Incompatible pack")
    settings = json.loads((folder / "config.json").read_text())
    rules = json.loads((folder / "decision_config.json").read_text())
    with torch.device("meta"):
        network = api.Network(
            SimpleNamespace(**settings["text_config"]), rules["recurrence"]
        )
    end = 0
    for name, entry in matrices.items():
        layer = network.get_submodule(name)
        rows, cols, fmt, offset, length = entry
        _, block, size = BLOCKS[fmt]
        if (
            tuple(layer.weight.shape) != (rows, cols)
            or offset != end
            or cols % block
            or length != rows * cols // block * size
        ):
            raise ValueError(name)
        end += length
        del layer.weight
        layer.product = Projection(device, file, name, entry)
    if device_mlp:
        for layer in network.layers:
            layer.mlp.forward = DeviceMLP(layer.mlp)
    if file.seek(0, 2) != end:
        raise ValueError("Truncated or oversized projection pack")
    network.load_state_dict(load_file(folder / "host.safetensors"), assign=True)
    with patch.object(api, "language", return_value=api.in_fp32(network)):
        return api.MobiusModel.from_pretrained(
            folder, device_map="cpu", extensions=False
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["reference", "htp", "vk"])
    parser.add_argument(
        "input", type=argparse.FileType("r"), nargs="?", default=sys.stdin
    )
    parser.add_argument("--pack", choices=LAYOUTS, default="q4k")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Keep weights resident and accept one JSON request per line",
    )
    parser.add_argument(
        "--device-mlp",
        action="store_true",
        help="Run each whole feed-forward sublayer as one device graph",
    )
    parser.add_argument(
        "--mapped",
        action="store_true",
        help="Map device weights and share the activation buffer with the worker",
    )
    args = parser.parse_args()
    if (args.device_mlp or args.mapped) and args.backend == "reference":
        parser.error("choose an accelerator for --mapped or --device-mlp")
    if args.repeat < 1:
        parser.error("repeat must be positive")
    from local.bf16 import modeling_mobius as api

    if args.stream:
        if args.repeat != 1:
            parser.error("streaming requires repeat=1")
        requests = (json.loads(line) for line in args.input if line.strip())
    else:
        requests = json.load(args.input)
        if isinstance(requests, dict):
            requests = [requests]
        if not requests:
            parser.error("empty workload")
    with contextlib.ExitStack() as stack:
        start = time.monotonic()
        device = None
        if args.backend == "reference":
            model = api.MobiusModel.from_pretrained(
                root, device_map="cpu", extensions=False
            )
        else:
            folder = Path("local") / args.pack
            file = stack.enter_context((folder / "projections.bin").open("rb"))
            device = stack.enter_context(
                Device(args.backend, file if args.mapped else None)
            )
            model = packed(folder, api, device, file, args.device_mlp)
        print(
            f"Initialization {time.monotonic() - start:.3f}s, device weights upload on first use",
            file=sys.stderr,
        )
        for i in range(args.repeat):
            for j, req in enumerate(requests):
                before = device.calls if device else 0
                t = time.monotonic()
                result = model.decide(req["state"], req["questions"])
                seconds = time.monotonic() - t
                if any("error" in a for a in result["answers"].values()):
                    raise ValueError(result["answers"])
                if device and len(device.ids) != 200:
                    raise RuntimeError("Incomplete accelerator coverage")
                print(
                    json.dumps(
                        {
                            "backend": args.backend,
                            "device_mlp": args.device_mlp,
                            "mapped": args.mapped,
                            "pack": args.pack if device else "bf16",
                            "repeat": i,
                            "case": j,
                            "seconds": seconds,
                            "calls": device.calls - before if device else 0,
                            "result": result,
                        },
                        allow_nan=False,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
