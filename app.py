"""Local browser UI. One connection per camera session or uploaded image."""
import asyncio
import io
import os
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from PIL import Image
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from vision import FacePipeline, Tracker

PORT = int(os.getenv("SMILO_PORT", "7860"))
ORIGINS = {f"http://{host}:{PORT}" for host in ("localhost", "127.0.0.1")}
MAX_BYTES = 3_000_000
pipeline = FacePipeline()
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def browser_policy(request, call_next):
    response = await call_next(request)
    response.headers.update({
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
        "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
        "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
            "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; "
            "connect-src 'self' ws://localhost:%d ws://127.0.0.1:%d" % (PORT, PORT),
    })
    return response


@app.get("/health")
def health():
    return {"status": "ok", "engine": type(pipeline.predictor).__name__}


def classify(data, tracker):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Invalid frame size")
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG"]) as image:
            if max(image.size) > 1600:
                raise ValueError("Frame dimensions exceed limit")
            frame = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid JPEG") from exc
    return pipeline.detect(frame, tracker)


@app.websocket("/frames")
async def frames(socket: WebSocket):
    origin = socket.headers.get("origin")
    if origin not in ORIGINS or origin != f"http://{socket.headers.get('host')}":
        await socket.close()
        return
    await socket.accept()
    tracker = Tracker()
    try:
        while True:
            message = await asyncio.wait_for(socket.receive(), timeout=60)
            if message["type"] == "websocket.disconnect":
                return
            data = message.get("bytes")
            try:
                faces = await run_in_threadpool(classify, data, tracker)
            except (cv2.error, ValueError):
                await socket.close(code=1003)
                return
            await socket.send_json(faces)
    except asyncio.TimeoutError:
        await socket.close(code=1001)
    except WebSocketDisconnect:
        pass


app.mount("/", StaticFiles(directory=Path(__file__).parent / "web", html=True))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, ws_max_size=MAX_BYTES,
                ws_max_queue=1, ws_per_message_deflate=False, access_log=False)
