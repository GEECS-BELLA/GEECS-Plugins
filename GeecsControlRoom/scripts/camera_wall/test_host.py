"""Focused tests for fidelity and the watched subscription's lifecycle."""

import asyncio
import unittest
from unittest.mock import Mock

import numpy as np
from host import Camera, encode
from p4p.client.raw import Finished
from p4p.nt import NTNDArray


class FrameTests(unittest.IsolatedAsyncioTestCase):
    """Verify exact counts and bounded monitoring."""

    def test_native_and_odd_edge_peak_counts(self):
        """Preserve high bits and include partial edge bins."""
        data = np.array([[0, 1, 33], [4095, 3, 65535], [7, 8, 9]], dtype=np.uint16)
        value = NTNDArray().wrap(data)
        for edge, expected in [(3, data), (2, [[4095, 65535], [8, 9]])]:
            meta, raw, _ = encode(value, edge, 65535)
            actual = np.frombuffer(raw, "<u2").reshape(meta["height"], meta["width"])
            np.testing.assert_array_equal(actual, expected)

    async def test_native_view_shares_monitor_and_expires_independently(self):
        """Switch resolution without serving the other representation's cache."""
        cam = Camera("bench", 2, 2, 65535, asyncio.Semaphore(2))
        ctx = Mock()
        cam.watch(ctx)
        pixels = np.array([[0, 1234, 2], [3, 4, 65535]], dtype=np.uint16)
        await ctx.monitor.call_args.args[1](NTNDArray().wrap(pixels))
        overview = await cam.latest()
        native = await cam.latest(native=True)
        self.assertNotEqual(overview[0], native[0])
        self.assertEqual(native[2], pixels.astype("<u2").tobytes())
        ctx.monitor.assert_called_once()
        cam.outputs[None].touched -= 6
        cam.expire(cam.touched + 1)
        self.assertNotIn(None, cam.outputs)
        self.assertIs(await cam.latest(), overview)
        cam.stop()

    async def test_sharing_terminal_event_and_late_callback(self):
        """A terminated subscription releases its slot and ignores late callbacks."""
        cam = Camera("bench", 16, 2, 4095, asyncio.Semaphore(2))
        ctx = Mock()
        cam.watch(ctx)
        callback = ctx.monitor.call_args.args[1]
        cam.watch(ctx)
        ctx.monitor.assert_called_once()
        value = NTNDArray().wrap(np.arange(16, dtype=np.uint16).reshape(4, 4))
        await callback(value)
        a, b = await asyncio.gather(cam.latest(), cam.latest())
        self.assertIs(a, b)
        self.assertIsNotNone(a)
        self.assertEqual(cam.encodes, 1)
        await callback(Finished())
        self.assertIsNone(cam.monitor)
        self.assertIsNone(await cam.latest())
        ctx.monitor.return_value = Mock()
        cam.watch(ctx)
        await callback(value)
        self.assertIsNone(cam.value)
        self.assertEqual(ctx.monitor.call_count, 2)
        cam.stop()
