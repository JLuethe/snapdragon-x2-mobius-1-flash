"""Accelerator operations for the pinned MOBIUS text network."""

import struct

import torch


class Attention:
    def __init__(self, device):
        self.device = device
        self.flash_calls = self.delta_calls = 0

    def invoke(self, op, n, keys, inputs, count):
        offset = 0
        slot = self.device.shared
        for x, dtype in inputs:
            buf = torch.frombuffer(slot, dtype=dtype, count=x.numel(), offset=offset)
            buf.view(x.shape).copy_(x)
            offset += buf.numel() * buf.element_size()
        self.device.sock.sendall(struct.pack("=5i", op, n, keys, 0, 0))
        self.device.exchange("attention", None, None)
        return torch.frombuffer(slot, dtype=torch.float32, count=count).clone()

    def scaled_dot_product_attention(self, q, k, v, *, enable_gqa):
        if (
            not enable_gqa
            or q.shape[:2] != (1, 16)
            or q.size(-1) != 256
            or k.shape != v.shape
            or k.shape[:2] != (1, 4)
            or k.size(-1) != 256
        ):
            raise ValueError("Unexpected document attention shape")
        keys = k.size(2)
        if keys > 4096:
            raise ValueError(
                "Device document attention supports up to 4096 key positions"
            )
        outputs = []
        for chunk in q.split(512, dim=2):
            n = chunk.size(2)
            out = self.invoke(
                -1,
                n,
                keys,
                [(chunk, torch.float32), (k, torch.float16), (v, torch.float16)],
                n * 4096,
            )
            outputs.append(out.view(n, 16, 256))
            self.flash_calls += 1
        return torch.cat(outputs).transpose(0, 1)[None].to(q.dtype)

    def recurrent(self, q, k, v, g, beta, state):
        # The kernel divides q by sqrt(128) internally. Its state is [H,V,K].
        n = len(v)
        if (
            n > 448
            or q.shape != k.shape
            or q.shape != (n, 16, 128)
            or v.shape != (n, 32, 128)
            or g.shape != beta.shape
            or g.shape != (n, 32)
            or state.shape != (32, 128, 128)
        ):
            raise ValueError("Unexpected recurrent input")
        tensors = [
            q.repeat_interleave(2, 1),
            k.repeat_interleave(2, 1),
            v,
            g,
            beta,
            state,
        ]
        raw = self.invoke(
            -2, n, 0, [(x, torch.float32) for x in tensors], n * 4096 + state.numel()
        )
        self.delta_calls += 1
        return raw[: n * 4096].view_as(v), raw[n * 4096 :].view_as(state)

    def install(self, network, mode):
        # Bind only this instance of the pinned upstream forward method. Neither
        # the downloaded files nor torch's global attention function are changed.
        from types import FunctionType, MethodType

        for layer in network.layers:
            if layer.kind == "self_attn":
                mod = layer.self_attn
                f = mod.forward.__func__
                if "scaled_dot_product_attention" not in f.__code__.co_names:
                    raise RuntimeError("Unrecognized MOBIUS forward")
                fn = FunctionType(
                    f.__code__,
                    dict(f.__globals__, F=self),
                    f.__name__,
                    f.__defaults__,
                    f.__closure__,
                )
                mod.forward = MethodType(fn, mod)
            elif mode in ("delta", "fused", "block", "layer"):
                mod = layer.linear_attn
                mod.forward = self.delta_forward(
                    mod, "block" if mode == "layer" else mode
                )
                if mode == "layer":
                    layer.forward = self.whole_layer(layer)

    def whole_layer(self, layer):
        separate = layer.forward

        def forward(x, run, turn, note, adapter):
            if note is not None or run.text < 3 or len(x) > 320 or run.count > 8:
                return separate(x, run, turn, note, adapter)
            mod = layer.linear_attn
            normal = layer.input_layernorm(x)
            fade = -mod.A_log.exp() * torch.nn.functional.softplus(
                mod.in_proj_a(normal, adapter) + mod.dt_bias
            )
            beta = mod.in_proj_b(normal, adapter).sigmoid().float()
            return self.block(mod, normal, run, fade, beta, layer, x)

        return forward

    def block(self, layer, x, run, fade, beta, parent=None, residual=None):
        parts = [
            layer.in_proj_qkv.product,
            layer.in_proj_z.product,
            layer.out_proj.product,
        ]
        tensors = [x, layer.conv1d.weight, fade, beta, layer.norm.weight]
        if parent is not None:
            mlp = parent.mlp
            parts.extend(
                [mlp.gate_proj.product, mlp.up_proj.product, mlp.down_proj.product]
            )
            tensors.extend([residual, 1 + parent.post_attention_layernorm.weight])
        ids = []
        for p in parts:
            if p.name not in self.device.ids:
                self.device.send_matrix(p.name, p.spec, 0, p.weights)
            ids.append(self.device.ids[p.name])
        if ids != list(range(ids[0], ids[0] + len(parts))):
            raise ValueError("Expected contiguous projection ids")
        lengths = [run.text, *run.real.sum(1).tolist()]
        slot = self.device.shared
        offset = 0
        for t in tensors:
            torch.frombuffer(
                slot, dtype=torch.float32, count=t.numel(), offset=offset
            ).view(t.shape).copy_(t)
            offset += 4 * t.numel()
        self.device.sock.sendall(
            struct.pack(
                f"={5 + len(lengths)}i",
                -5 if parent is not None else -4,
                len(x),
                len(lengths),
                ids[0],
                0,
                *lengths,
            )
        )
        self.device.exchange("recurrent block", None, None)
        self.device.calls += len(parts)
        self.delta_calls += len(lengths)
        sizes = (len(x) * 4096, 3 * 8192, 32 * 128 * 128)
        out, tail, state = torch.frombuffer(
            slot, dtype=torch.float32, count=sum(sizes)
        ).split(sizes)
        return out.view_as(x).to(x.dtype, copy=True), (
            tail.view(3, 8192).to(x.dtype, copy=True),
            state.view(32, 128, 128).clone(),
        )

    def delta_forward(self, layer, mode):
        from local.bf16.mobius_network import REACH, projected, unit

        def forward(x, run, turn, note, adapter):
            fade = -layer.A_log.exp() * torch.nn.functional.softplus(
                layer.in_proj_a(x, adapter) + layer.dt_bias
            )
            beta = layer.in_proj_b(x, adapter).sigmoid().float()
            if (
                mode == "block"
                and note is None
                and run.text >= 3
                and len(x) <= 512
                and run.count <= 8
            ):
                return self.block(layer, x, run, fade, beta)
            mixed, gate = projected(x, adapter, layer.in_proj_qkv, layer.in_proj_z)
            if note is None:
                tail = mixed.new_zeros(REACH, mixed.shape[1])
                memory = torch.zeros(32, 128, 128)
            else:
                tail, memory = note
            if mode in ("fused", "block"):
                outputs = []
                start = 0
                for branch, length in enumerate([run.text, *run.real.sum(1).tolist()]):
                    state = memory
                    history = tail
                    for pos in range(start, start + length, 384):
                        span = slice(pos, min(pos + 384, start + length))
                        seq = torch.cat((history, mixed[span]))
                        n = len(seq) - REACH
                        tensors = [
                            seq,
                            layer.conv1d.weight,
                            fade[span],
                            beta[span],
                            state,
                            gate[span],
                            layer.norm.weight,
                        ]
                        raw = self.invoke(
                            -3,
                            n,
                            0,
                            [(t, torch.float32) for t in tensors],
                            n * 4096 + state.numel(),
                        )
                        outputs.append(raw[: n * 4096].view(n, 4096))
                        state = raw[n * 4096 :].view_as(state)
                        history = seq[-REACH:]
                        self.delta_calls += 1
                    if branch == 0:
                        memory, tail = state, history.clone()
                    start += length
                return layer.out_proj(torch.cat(outputs).to(x.dtype), adapter), (
                    tail,
                    memory,
                )
            mixed = torch.cat((tail, mixed))
            qk, v = layer.convolve(mixed, run.before).split(layer.parts, -1)
            q, k = unit(qk.view(len(x), 2, 16, 128)).unbind(1)
            v = v.reshape(-1, 32, 128)
            outputs = []
            # Each question starts at the same end-of-document state.
            start = 0
            for branch, length in enumerate([run.text, *run.real.sum(1).tolist()]):
                state = memory
                for pos in range(start, start + length, 448):
                    span = slice(pos, min(pos + 448, start + length))
                    y, state = self.recurrent(
                        q[span], k[span], v[span], fade[span], beta[span], state
                    )
                    outputs.append(y)
                if branch == 0:
                    memory = state
                start += length
            out = torch.cat(outputs).to(x.dtype)
            z = layer.norm(out, gate.view_as(out)).flatten(1)
            return layer.out_proj(z, adapter), (
                mixed[run.text : run.text + REACH].clone(),
                memory,
            )

        return forward
