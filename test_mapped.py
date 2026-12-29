"""Small transport checks with no model or device dependency."""

import mmap
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from device import Device


class MappingTests(unittest.TestCase):
    def test_worker_ack(self):
        dev = Device.__new__(Device)
        dev.shared = object()
        dev.sock = Mock()
        dev.proc = Mock()
        for ack in (b"", b"?"):
            dev.sock.recv.return_value = ack
            with self.assertRaises(RuntimeError):
                dev.exchange("test", None, None)
        dev.sock.recv.return_value = b"!"
        dev.exchange("test", None, None)
        dev.sock.sendall.assert_not_called()

    def test_split_and_reuse(self):
        try:
            import torch
        except ImportError:
            self.skipTest("run in project venv for the activation test")
        from run import dispatch

        x = torch.arange(513 * 6, dtype=torch.bfloat16).view(513, 6)[:, ::2]
        for cols in (1, 5):
            for shared in (False, True):
                sizes = []

                def submit(width, inputs, outputs, sizes=sizes, cols=cols):
                    sizes.append(width)
                    a = torch.frombuffer(inputs, dtype=torch.float32).view(width, 3)
                    b = torch.frombuffer(outputs, dtype=torch.float32).view(width, cols)
                    b.copy_(a.sum(dim=1, keepdim=True))

                with mmap.mmap(-1, 512 * 5 * 4) as slot:
                    device = SimpleNamespace(shared=slot if shared else None)
                    out = dispatch(device, x, cols, submit)
                    slot[:] = bytes(len(slot))
                    expected = x.float().sum(dim=1, keepdim=True).expand(-1, cols)
                    self.assertEqual(sizes, [512, 1])
                    self.assertTrue(torch.equal(out, expected.to(x.dtype)))


if __name__ == "__main__":
    unittest.main()
