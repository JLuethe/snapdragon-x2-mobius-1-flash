"""A separate GGML process owns all device allocations for one model."""

import mmap
import os
import socket
import struct
import subprocess
from pathlib import Path

Z = Path(os.getenv("ZAYA_ROOT", "../snapdragon-x2-zaya-diffusion")).resolve()
RPC = Path(
    os.getenv("FASTRPC_LIB", "../X2-NVIDIA-Nemotron-Labs-Dory2.0/.local/v04/rpc-lib")
).resolve()
VK = Path(
    os.getenv(
        "VK_MODULE",
        "../snapdragon-x2-opencl-lab/.lab/vulkan-module/bin/libggml-vulkan.so",
    )
).resolve()
BLOCKS = {"q4k": (12, 256, 144), "q8": (8, 32, 34), "q4": (2, 32, 18)}


def launch(backend, fd, extra=(), tiled=False):
    env = {
        key: os.environ[key]
        for key in ("HOME", "PATH", "XDG_RUNTIME_DIR")
        if key in os.environ
    }
    env["LD_LIBRARY_PATH"] = str(Z / "build/bin")
    if tiled:
        env["MOBIUS_TILED"] = "1"
    if backend == "htp":
        plugin = Z / "local/npu/safe/standard/libggml-hexagon.so"
        name = "HTP0"
        dsp = Z / "local/hexagon/dsp"
        env.update(
            ADSP_LIBRARY_PATH=str(dsp),
            LD_LIBRARY_PATH=f"{Z}/local/npu/lib:{dsp}:{RPC}:{Z}/build/bin",
            GGML_HEXAGON_HOSTBUF="0",
            GGML_HEXAGON_OPLOWER="0",
            GGML_HEXAGON_MM_SELECT="2",
            GGML_HEXAGON_FA_SELECT="2",
            GGML_HEXAGON_PROFILE="1" if os.getenv("MOBIUS_PROFILE") == "1" else "0",
            GGML_HEXAGON_VERBOSE="1" if os.getenv("MOBIUS_PROFILE") == "1" else "0",
            ZAYA_STRICT="1",
        )
    elif backend == "vk":
        plugin, name = VK, "Vulkan0"
        env["VK_DRIVER_FILES"] = os.getenv(
            "VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/freedreno_icd.json"
        )
    else:
        raise ValueError(backend)
    if not plugin.is_file():
        raise FileNotFoundError(plugin)
    return subprocess.Popen(
        ["local/worker", plugin, str(fd), name, *map(str, extra)],
        pass_fds=(fd, *extra),
        env=env,
        stdout=subprocess.DEVNULL,
    )


class Device:
    def __init__(self, backend, pack=None, tiled=False):
        self.sock, child = socket.socketpair()
        self.sock.settimeout(120)
        self.shared = None
        with child:
            if pack is None:
                self.proc = launch(backend, child.fileno())
            else:
                fd = os.memfd_create("mobius-activation")
                try:
                    size = 512 * 12288 * 4
                    os.ftruncate(fd, size)
                    self.shared = mmap.mmap(fd, size)
                    self.proc = launch(
                        backend, child.fileno(), (pack.fileno(), fd), tiled
                    )
                finally:
                    os.close(fd)
        self.ids = {}
        self.calls = 0

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        self.sock.close()
        try:
            status = self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise
        finally:
            if self.shared is not None:
                self.shared.close()
        if status and not kind:
            raise RuntimeError(f"worker exited {status}")

    def send_matrix(self, name, spec, width, weights):
        rows, cols, fmt = spec
        dtype, block, size = BLOCKS[fmt]
        new = name not in self.ids
        index = self.ids.setdefault(name, len(self.ids))
        self.sock.sendall(struct.pack("=5i", index, width, cols, rows, dtype))
        if new:
            self.sock.sendall(struct.pack("64s", name.encode()))
            if self.shared is not None:
                self.sock.sendall(struct.pack("=Q", weights()))
                return index
            data = weights()
            if len(data) != rows * cols // block * size:
                raise ValueError("wrong projection size")
            self.sock.sendall(data)
        return index

    def product(self, name, spec, width, inputs, output, weights):
        rows, cols, _ = spec
        if len(inputs) != width * cols * 4 or len(output) != width * rows * 4:
            raise ValueError("wrong activation size")
        self.send_matrix(name, spec, width, weights)
        self.exchange(name, inputs, output)
        self.calls += 1

    def mlp(self, parts, width, inputs, output):
        if len(inputs) != width * 4096 * 4 or len(inputs) != len(output):
            raise ValueError("wrong MLP size")
        ids = []
        for p in parts:
            if p.name not in self.ids:
                self.send_matrix(p.name, p.spec, 0, p.weights)
            ids.append(self.ids[p.name])
        if ids != list(range(ids[0], ids[0] + 3)):
            raise ValueError("expected contiguous gate, up, down matrices")
        gate = parts[0]
        self.send_matrix(gate.name, gate.spec, -width, gate.weights)
        self.exchange(gate.name, inputs, output)
        self.calls += 3

    def exchange(self, name, inputs, output):
        if self.shared is not None:
            if self.sock.recv(1) != b"!":
                raise RuntimeError(f"{name} shared worker stopped ({self.proc.poll()})")
            # The worker has replaced the input in the shared slot.
            return
        self.sock.sendall(inputs)
        view = memoryview(output)
        while view:
            n = self.sock.recv_into(view)
            if not n:
                raise RuntimeError(f"{name} worker stopped ({self.proc.poll()})")
            view = view[n:]
