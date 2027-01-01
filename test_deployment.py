"""Regression checks for the loopback server's privacy and input limits."""
import unittest
from unittest.mock import AsyncMock, Mock

import cv2
import numpy as np

import app
from vision import Tracker


class InputTests(unittest.TestCase):
    def test_jpeg_limits(self):
        image = np.zeros((10, 1601, 3), dtype=np.uint8)
        for data in (None, b"invalid", b"x"*(app.MAX_BYTES+1),
                     cv2.imencode(".png", image[:, :50])[1].tobytes(),
                     cv2.imencode(".jpg", image)[1].tobytes()):
            with self.subTest(size=len(data or b"")), self.assertRaises(ValueError):
                app.classify(data, Tracker())


class OriginTests(unittest.IsolatedAsyncioTestCase):
    async def test_origin_checks(self):
        local = f"127.0.0.1:{app.PORT}"
        for host, origin in [(local, None), (local, "http://example.com"),
                             ("example.com", "http://example.com"),
                             (local, f"http://localhost:{app.PORT}")]:
            socket = Mock(headers={"origin": origin, "host": host},
                          close=AsyncMock(), accept=AsyncMock())
            await app.frames(socket)
            socket.accept.assert_not_awaited()
            socket.close.assert_awaited_once()

    async def test_text_rejected(self):
        host = f"localhost:{app.PORT}"
        socket = Mock(headers={"host": host, "origin": f"http://{host}"},
                      receive=AsyncMock(return_value={"type": "websocket.receive", "text": "x"}),
                      close=AsyncMock(), accept=AsyncMock())
        await app.frames(socket)
        socket.accept.assert_awaited_once()
        socket.close.assert_awaited_once_with(code=1003)
