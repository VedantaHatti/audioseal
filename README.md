# AudioSeal WebSocket streaming server

Minimal FastAPI server that watermarks audio with AudioSeal’s streaming generator (`audioseal_wm_streaming`), plus concurrency test clients.

Upstream AudioSeal library lives in `src/audioseal/`. Official docs: [facebookresearch/audioseal](https://github.com/facebookresearch/audioseal).

## Setup

```bash
pip install -e .
pip install fastapi "uvicorn[standard]" soundfile websockets
```

Optional for resampling in clients: `librosa` or `torchaudio`.

## Run the server

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

- **Endpoint:** `ws://localhost:8000/ws/watermark`
- **Input/output:** mono PCM 16-bit little-endian @ 16 kHz
- **Protocol:** send binary PCM (chunked or one full payload), then text `EOS`
- Server replies with watermarked PCM in the same format

## How concurrency works

One generator is loaded once. AudioSeal allows only one `model.streaming(...)` context at a time, so the server:

1. Serializes inference with an `asyncio.Lock`
2. Keeps a private streaming-state bag per WebSocket client
3. On each chunk: lock → `streaming(1)` → restore client state → watermark → save state → unlock

Clients can connect and send in parallel. Their buffers and messages stay separate; only model forwards are queued.

## Test clients

Put `input.wav` in the repo root.

```bash
# Paced 100 ms chunks, concurrent clients
python test_client.py

# Full file in ONE binary message per client
python test_client_full_send.py

# Detect watermarks on outputs
python verify_watermark.py
```

Expected: `input.wav` → no watermark; client outputs → watermark yes, message `0x0000`.
