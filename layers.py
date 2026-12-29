"""Additional Hexagon graphs for rank-16 adapters, gates, RMS and questions."""

import struct
from collections import Counter
from types import FunctionType, MethodType

import torch

from run import dispatch


class Layers:
    def __init__(self, ops):
        self.ops = ops
        self.device = ops.device
        self.ids = {}
        self.reset()

    def reset(self):
        self.counts = Counter()

    def matrix(self, t):
        key = t.data_ptr()
        if key not in self.ids:
            idx = len(self.ids)
            rows, d = t.shape
            slot = torch.frombuffer(
                self.device.shared, dtype=torch.float16, count=t.numel()
            )
            slot.view_as(t).copy_(t)
            self.device.sock.sendall(struct.pack("=5i", -11, idx, d, rows, 0))
            self.device.exchange("auxiliary matrix", None, None)
            self.ids[key] = idx
        return self.ids[key]

    def linear(self, layer):
        small = hasattr(layer, "weight")
        original = layer.forward

        def forward(x, adapter=None, read=None):
            adapted = adapter in layer.adapters
            if not adapted and not small:
                return original(x, adapter, read)
            if small:
                idx = -1 - self.matrix(layer.weight)
            else:
                p = layer.product
                idx = self.ops.first_id([p])
            lo, hi = (
                (self.matrix(t) for t in layer.adapters[adapter])
                if adapted
                else (-1, -1)
            )

            def submit(n, src, dst):
                self.device.sock.sendall(struct.pack("=5i", -12, n, idx, lo, hi))
                self.device.exchange("adapted projection", None, None)
                if small:
                    self.counts["gate"] += 1
                else:
                    self.device.calls += 1
                if adapted:
                    self.counts["adapter"] += 1

            return dispatch(self.device, x, layer.out, submit)

        return forward

    def norm(self, layer):
        if layer.eps != 1e-6:
            raise ValueError("Unexpected RMS epsilon")
        gain = 1 + layer.weight.detach().float()
        d = len(gain)

        def forward(x):
            rows = x.reshape(-1, d)
            out = []
            for part in rows.split(2097152 // d):
                out.append(
                    self.ops.invoke(
                        -13,
                        len(part),
                        d,
                        [(part, torch.float32), (gain, torch.float32)],
                        part.numel(),
                    )
                )
                self.counts["norm"] += 1
            return (out[0] if len(out) == 1 else torch.cat(out)).view_as(x).to(x.dtype)

        return forward

    def attend(self, q, k, v, note, real):
        # The pinned forward packs questions side by side with right padding.
        # Each independent query sees only the shared prefix and its own real keys.
        out = torch.zeros_like(q)
        for i, length in enumerate(real.sum(1).tolist()):
            kv = [
                torch.cat((past, new[i : i + 1, :, :length]), 2)
                for past, new in zip(note, (k, v), strict=True)
            ]
            out[i : i + 1, :, :length] = self.ops.scaled_dot_product_attention(
                q[i : i + 1, :, :length], *kv, enable_gqa=True
            )
            self.counts["question"] += 1
        return out

    def mlp(self, mlp):
        mods = (mlp.gate_proj, mlp.up_proj, mlp.down_proj)
        parts = [m.product for m in mods]

        def forward(x, adapter):
            if adapter is None:

                def plain(n, src, dst):
                    self.device.mlp(parts, n, src, dst)
                    self.counts["mlp"] += 1

                return dispatch(self.device, x, 4096, plain)
            first = self.ops.first_id(parts)
            ids = [self.matrix(t) for m in mods for t in m.adapters[adapter]]
            if ids != list(range(ids[0], ids[0] + 6)):
                raise ValueError("Noncontiguous adapter matrices")

            def submit(n, src, dst):
                self.device.sock.sendall(struct.pack("=5i", -14, n, first, ids[0], 0))
                self.device.exchange("adapter MLP", None, None)
                self.device.calls += 3
                self.counts["adapter"] += 3
                self.counts["mlp"] += 1

            return dispatch(self.device, x, 4096, submit)

        return forward

    def install(self, network, fuse_mlp=True):
        from local.bf16.mobius_network import Linear, Norm

        for layer in network.layers:
            if fuse_mlp:
                layer.mlp.forward = self.mlp(layer.mlp)
            if layer.kind == "self_attn":
                mod = layer.self_attn
                f = mod.forward.__func__
                fn = FunctionType(
                    f.__code__,
                    dict(f.__globals__, attend=self.attend),
                    f.__name__,
                    f.__defaults__,
                    f.__closure__,
                )
                mod.forward = MethodType(fn, mod)
        for layer in network.modules():
            if isinstance(layer, Linear):
                layer.forward = self.linear(layer)
            elif isinstance(layer, Norm):
                layer.forward = self.norm(layer)
