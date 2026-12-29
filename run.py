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


def packed(folder, api, device, file, device_mlp, *, extensions=()):
    if extensions and device_mlp:
        raise ValueError("Use separate projections for extension adapters")
    info = json.loads((folder / "x2.json").read_text())
    matrices = info["matrices"]
    tiled = folder.name == "v81"
    if (
        info["layout"] != ("mobius-htp-v81-v1" if tiled else "mobius-x2-v1")
        or info["mode"] != folder.name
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
        if tiled:
            if fmt != "q4k":
                raise ValueError("Unsupported HTP weight type")
            block, size = 32, 20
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
            root if extensions else folder,
            device_map="cpu",
            extensions=extensions or False,
        )


def final_count(questions):
    # Sets expand into multiple questions. Extensions may need the same document again.
    if all(
        isinstance(q, dict) and q.get("type") in ("choice", "score", "noul")
        for q in questions.values()
    ):
        return len(questions)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["reference", "htp", "vk"])
    parser.add_argument(
        "input", type=argparse.FileType("r"), nargs="?", default=sys.stdin
    )
    parser.add_argument("--pack", choices=(*LAYOUTS, "v81", "turbo"), default=None)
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
    parser.add_argument(
        "--attention",
        choices=["host", "flash", "delta", "fused", "block", "layer"],
        default="host",
        help="Hexagon document attention, optionally with recurrent delta layers",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Hexagon layer graphs, preferring installed v81 tiles",
    )
    parser.add_argument(
        "--joint",
        action="store_true",
        help="Include isolated question branches in document Flash Attention",
    )
    parser.add_argument(
        "--grouped",
        action="store_true",
        help="Submit full-attention QKV projections in one graph",
    )
    parser.add_argument(
        "--merged",
        action="store_true",
        help="Group QKV and fuse masked attention through the MLP",
    )
    parser.add_argument(
        "--final-only",
        action="store_true",
        help="Skip recurrent state export for single-batch core decisions",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Run extensions on Hexagon with Adreno vision (trusted local input)",
    )
    parser.add_argument(
        "--npu-layers",
        action="store_true",
        help="Offload remaining RMS norms, gates and question attention with --fast",
    )
    args = parser.parse_args()
    extensions = ()
    if args.hybrid:
        if (
            args.fast
            or args.device_mlp
            or args.attention != "host"
            or args.final_only
            or args.merged
            or args.grouped
            or args.joint
        ):
            parser.error("--hybrid selects its own adapter-compatible graphs")
        extensions = ("extract", "span", "relation", "verify", "box", "track")
        args.attention = "fused"
        args.npu_layers = True
    elif args.npu_layers and (not args.fast or args.joint or args.merged):
        parser.error("--npu-layers requires --fast without --joint or --merged")
    if args.final_only and not args.fast and args.attention not in ("layer", "block"):
        parser.error("--final-only requires --fast or block/layer attention")
    if args.merged:
        if not args.fast and args.attention != "layer":
            parser.error("--merged requires --fast or --attention layer")
        args.grouped = True
    if args.fast:
        if args.attention != "host":
            parser.error("Use either --fast or --attention")
        args.attention = "layer"
    if args.pack is None:
        args.pack = (
            "v81"
            if (args.fast or args.hybrid) and Path("local/v81/x2.json").is_file()
            else "q4k"
        )
    if args.attention == "layer":
        args.device_mlp = True
    accelerated = args.attention != "host"
    if (args.joint or args.grouped) and not accelerated:
        parser.error("--joint/--grouped require --fast or device attention")
    if accelerated or args.pack == "v81":
        if args.backend != "htp":
            parser.error("device attention requires htp")
        args.mapped = True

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
        extra = gpu = device = None
        if args.backend == "reference":
            model = api.MobiusModel.from_pretrained(
                root, device_map="cpu", extensions=False
            )
        else:
            folder = Path("local") / args.pack
            file = stack.enter_context((folder / "projections.bin").open("rb"))
            device = stack.enter_context(
                Device(
                    args.backend,
                    file if args.mapped else None,
                    tiled=args.pack == "v81",
                )
            )
            model = packed(
                folder, api, device, file, args.device_mlp, extensions=extensions
            )
            if accelerated:
                from attention import Attention

                ops = Attention(device)
                ops.install(
                    model.network, args.attention, args.joint, args.grouped, args.merged
                )
                if args.npu_layers:
                    from layers import Layers

                    extra = Layers(ops)
                    extra.install(model.network)
                if args.hybrid:
                    from vision import LazyVision

                    gpu = LazyVision(model.eyes, stack)
        print(
            f"Initialization {time.monotonic() - start:.3f}s, device weights upload on first use",
            file=sys.stderr,
        )
        for i in range(args.repeat):
            for j, req in enumerate(requests):
                before = device.calls if device else 0
                if accelerated:
                    ops.flash_calls = ops.delta_calls = 0
                    ops.joint_calls = ops.qkv_calls = ops.omitted = 0
                    ops.final_count = (
                        final_count(req["questions"]) if args.final_only else 0
                    )
                if extra:
                    extra.reset()
                gpu_before = gpu.calls if gpu else 0
                t = time.monotonic()
                if args.hybrid:
                    result = model.decide(
                        req["state"],
                        req["questions"],
                        assets=req.get("assets"),
                        roles=req.get("roles"),
                    )
                else:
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
                            "htp_layers": extra.counts if extra else {},
                            "vision_graphs": gpu.calls - gpu_before if gpu else 0,
                            "device_mlp": args.device_mlp,
                            "mapped": args.mapped,
                            "attention": args.attention,
                            "omitted_notes": ops.omitted if accelerated else 0,
                            "merged": args.merged,
                            "qkv_calls": ops.qkv_calls if accelerated else 0,
                            "joint_calls": ops.joint_calls if accelerated else 0,
                            "flash_calls": ops.flash_calls if accelerated else 0,
                            "delta_calls": ops.delta_calls if accelerated else 0,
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
