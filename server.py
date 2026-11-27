"""Minimal FastAPI WebSocket server for AudioSeal streaming watermarking.

Expects mono PCM 16-bit little-endian @ 16 kHz binary frames on /ws/watermark.
Returns watermarked PCM in the same format.

Supports multiple clients on one shared generator via get/set_streaming_state
with an asyncio.Lock serializing inference.

Run:
  pip install fastapi uvicorn
  uvicorn server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from audioseal import AudioSeal

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2  # int16

app = FastAPI()

device = torch.device("cpu")
model = AudioSeal.load_generator("audioseal_wm_streaming")
model.eval()
model.to(device)

FRAME_SIZE = model.frame_size  # 320 samples for audioseal_wm_streaming
model_lock = asyncio.Lock()


def pcm16_to_float(data: bytes) -> torch.Tensor:
    pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    return torch.from_numpy(pcm).to(device).view(1, 1, -1)


def float_to_pcm16(wav: torch.Tensor) -> bytes:
    pcm = (wav.detach().float().cpu().numpy().reshape(-1) * 32767.0).clip(
        -32768, 32767
    ).astype("<i2")
    return pcm.tobytes()


async def watermark_frames(
    chunk: torch.Tensor,
    client_state: Optional[Dict[str, Any]],
    message: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Serialize inference; restore/save per-client streaming state around one call."""
    async with model_lock:
        with torch.no_grad(), model.streaming(batch_size=1):
            if client_state is not None:
                model.set_streaming_state(client_state)
            watermarked = model(chunk, message=message, alpha=1)
            client_state = model.get_streaming_state()
        return watermarked, client_state


@app.websocket("/ws/watermark")
async def ws_watermark(websocket: WebSocket) -> None:
    await websocket.accept()

    # Per-client isolation: own message + streaming state bag.
    client_message = torch.zeros(1, 16, dtype=torch.int32, device=device)
    client_state: Optional[Dict[str, Any]] = None

    # Incomplete PCM bytes (odd trailing byte) and incomplete sample buffer.
    byte_buf = b""
    sample_buf = torch.empty(0, device=device)

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            data = message.get("bytes")
            if data is None:
                # Ignore text / empty frames; client may send a ping-like control.
                if message.get("text") == "EOS":
                    break
                continue

            byte_buf += data
            usable = len(byte_buf) - (len(byte_buf) % BYTES_PER_SAMPLE)
            if usable == 0:
                continue

            chunk = pcm16_to_float(byte_buf[:usable])
            byte_buf = byte_buf[usable:]
            sample_buf = torch.cat([sample_buf, chunk.view(-1)], dim=0)

            n_complete = (sample_buf.numel() // FRAME_SIZE) * FRAME_SIZE
            if n_complete == 0:
                continue

            frames = sample_buf[:n_complete].view(1, 1, -1)
            sample_buf = sample_buf[n_complete:]
            watermarked, client_state = await watermark_frames(
                frames, client_state, client_message
            )
            await websocket.send_bytes(float_to_pcm16(watermarked))

    except WebSocketDisconnect:
        pass
    finally:
        # End of stream: pad remainder to one frame, watermark with same client state, trim.
        try:
            if sample_buf.numel() > 0 or byte_buf:
                if byte_buf:
                    # Drop a lone trailing half-sample if present.
                    usable = len(byte_buf) - (len(byte_buf) % BYTES_PER_SAMPLE)
                    if usable:
                        sample_buf = torch.cat(
                            [sample_buf, pcm16_to_float(byte_buf[:usable]).view(-1)],
                            dim=0,
                        )
                if sample_buf.numel() > 0:
                    length = sample_buf.numel()
                    pad = (-length) % FRAME_SIZE
                    chunk = sample_buf.view(1, 1, -1)
                    if pad:
                        chunk = torch.nn.functional.pad(chunk, (0, pad))
                    watermarked, client_state = await watermark_frames(
                        chunk, client_state, client_message
                    )
                    watermarked = watermarked[..., :length]
                    try:
                        await websocket.send_bytes(float_to_pcm16(watermarked))
                    except Exception:
                        pass
        finally:
            # Drop client-owned state so live objects are not retained after the session.
            client_state = None
            del client_message
