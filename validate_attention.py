import torch
import torch.nn.functional as F

from attention import Attention, joint_mask
from device import Device


def compare(label, actual, ref):
    error = float((actual - ref).norm() / ref.norm())
    print(
        label,
        "relative L2",
        error,
        "max abs",
        float((actual - ref).abs().max()),
        flush=True,
    )
    if not error < 0.025:
        raise ValueError(label)


def validate():
    torch.manual_seed(42)
    with open("local/q4k/projections.bin", "rb") as pack, Device("htp", pack) as dev:
        api = Attention(dev)
        for n in [64, 97, 171]:
            q = torch.randn(1, 16, n, 256)
            k, v = torch.randn(2, 1, 4, n, 256)
            out = api.scaled_dot_product_attention(q, k, v, enable_gqa=True)
            logits = (q @ k.repeat_interleave(4, 1).transpose(-2, -1)) / 16
            compare(f"flash {n}", out, logits.softmax(-1) @ v.repeat_interleave(4, 1))
        for text, lengths in [(83, [33, 55]), (64, [64, 64]), (256, [128, 128])]:
            n = text + sum(lengths)
            q = torch.randn(16, n, 256)
            k, v = torch.randn(2, 4, n, 256)
            mask = joint_mask(text, lengths)
            out = api.invoke(
                -6,
                n,
                n,
                [
                    (q, torch.float32),
                    (k, torch.float16),
                    (v, torch.float16),
                    (mask, torch.float16),
                ],
                n * 4096,
            ).view(n, 16, 256)
            # Compute each branch independently, never reading a sibling key.
            start = 0
            for size in [text, *lengths]:
                end = start + size
                idx = list(range(text)) + (list(range(start, end)) if start else [])
                scores = q[:, start:end] @ k[:, idx].repeat_interleave(4, 0).mT / 16
                expected = scores.softmax(-1) @ v[:, idx].repeat_interleave(4, 0)
                compare(
                    f"joint {n} rows {start}-{end}",
                    out[start:end].transpose(0, 1),
                    expected,
                )
                start = end
        for n in [64, 97]:
            q, k = F.normalize(torch.randn(2, n, 16, 128), dim=-1)
            v = torch.randn(n, 32, 128)
            g = -torch.rand(n, 32) * 0.1
            beta = torch.rand(n, 32)
            state = torch.randn(32, 128, 128) * 0.05
            out, last = api.recurrent(q, k, v, g, beta, state)
            expected = []
            for i in range(n):
                key = k[i].repeat_interleave(2, 0).unsqueeze(-1)
                query = q[i].repeat_interleave(2, 0).unsqueeze(-1)
                state = state * g[i, :, None, None].exp()
                state += (
                    (v[i, ..., None] - state @ key) * beta[i, :, None, None]
                ) @ key.mT
                expected.append((state @ query).squeeze(-1) / 128**0.5)
            compare(f"delta {n}", out, torch.stack(expected))
            compare(f"state {n}", last, state)


if __name__ == "__main__":
    validate()
