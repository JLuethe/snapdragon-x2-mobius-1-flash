"""Check one 4096x4096 Q8_0 product on the requested real device."""

import struct
import sys

from device import Device

with Device(sys.argv[1]) as dev:
    x = struct.pack("f", 1.0) * (4096 * 16)
    y = bytearray(len(x))
    for i in range(2):
        dev.product(
            "probe",
            (4096, 4096, "q8"),
            16,
            x,
            y,
            lambda: (struct.pack("e", 1 / 128) + bytes([1]) * 32) * (4096 * 128),
        )
        lo, hi = min(memoryview(y).cast("f")), max(memoryview(y).cast("f"))
        print("expected 32, range", lo, hi)
        if not (31.5 < lo <= hi < 32.5):
            raise RuntimeError("unexpected result")
