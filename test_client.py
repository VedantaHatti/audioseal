import asyncio
import time
import traceback

import numpy as np
import soundfile as sf
import websockets

INPUT_FILE = "input.wav"
WS_URL = "ws://localhost:8000/ws/watermark"
NUM_CLIENTS = 10

SAMPLE_RATE = 16000
CHUNK_MS = 100
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_MS // 1000  # 1600


def load_pcm(path: str) -> np.ndarray:
    audio, sr = sf.read(path)

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if sr != SAMPLE_RATE:
        import librosa

        audio = librosa.resample(
            audio.astype(np.float32),
            orig_sr=sr,
            target_sr=SAMPLE_RATE,
        )

    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767).astype(np.int16)


async def run_client(client_id: int, pcm: np.ndarray, output_file: str) -> bool:
    """Run one streaming client. Returns True on success."""
    input_duration = len(pcm) / SAMPLE_RATE
    chunks = [pcm[i : i + CHUNK_SAMPLES] for i in range(0, len(pcm), CHUNK_SAMPLES)]
    received_chunks = []
    t_start = None
    t_end = None
    chunks_sent = 0

    print(f"[client_{client_id}] Connecting to {WS_URL}...")

    try:
        async with websockets.connect(WS_URL, max_size=None) as ws:
            print(f"[client_{client_id}] Connection status: CONNECTED")

            async def receiver():
                nonlocal t_end
                while True:
                    try:
                        message = await ws.recv()
                        if isinstance(message, bytes):
                            received_chunks.append(message)
                            t_end = time.perf_counter()
                    except websockets.exceptions.ConnectionClosed:
                        break

            recv_task = asyncio.create_task(receiver())

            for i, chunk in enumerate(chunks):
                if t_start is None:
                    t_start = time.perf_counter()
                await ws.send(chunk.tobytes())
                chunks_sent += 1
                if i < len(chunks) - 1:
                    await asyncio.sleep(0.1)

            await ws.send("EOS")
            await recv_task

    except Exception as exc:
        print(f"[client_{client_id}] Success: NO")
        print(f"[client_{client_id}] Failure: {exc}")
        print(f"[client_{client_id}] Input duration: {input_duration:.2f}s")
        print(f"[client_{client_id}] Chunks sent: {chunks_sent}")
        print(f"[client_{client_id}] Chunks received: {len(received_chunks)}")
        traceback.print_exc()
        return False

    if not received_chunks or t_start is None or t_end is None:
        print(f"[client_{client_id}] Success: NO")
        print(f"[client_{client_id}] Failure: no watermarked audio received")
        print(f"[client_{client_id}] Input duration: {input_duration:.2f}s")
        print(f"[client_{client_id}] Chunks sent: {chunks_sent}")
        print(f"[client_{client_id}] Chunks received: {len(received_chunks)}")
        return False

    output_pcm = np.frombuffer(b"".join(received_chunks), dtype=np.int16)
    output_duration = len(output_pcm) / SAMPLE_RATE
    elapsed = t_end - t_start
    rtf = elapsed / input_duration

    sf.write(output_file, output_pcm, SAMPLE_RATE, subtype="PCM_16")

    print(f"[client_{client_id}] Success: YES")
    print(f"[client_{client_id}] Input duration: {input_duration:.2f}s")
    print(f"[client_{client_id}] Chunks sent: {chunks_sent}")
    print(f"[client_{client_id}] Chunks received: {len(received_chunks)}")
    print(f"[client_{client_id}] Output duration: {output_duration:.2f}s")
    print(f"[client_{client_id}] Total elapsed time: {elapsed:.2f}s")
    print(f"[client_{client_id}] RTF: {rtf:.3f}")
    print(f"[client_{client_id}] Output saved: {output_file}")
    return True


async def main():
    pcm = load_pcm(INPUT_FILE)

    print(f"Starting {NUM_CLIENTS}-client concurrency test...")
    t0 = time.perf_counter()
    results = await asyncio.gather(
        *[
            run_client(i, pcm, f"client_{i}_output.wav")
            for i in range(1, NUM_CLIENTS + 1)
        ]
    )
    total_duration = time.perf_counter() - t0

    successes = sum(1 for ok in results if ok)
    failures = NUM_CLIENTS - successes

    print()
    print("=== Concurrency test summary ===")
    print(f"Clients: {NUM_CLIENTS}")
    print(f"Successes: {successes}")
    print(f"Failures: {failures}")
    print(f"Total concurrency test duration: {total_duration:.2f}s")


if __name__ == "__main__":
    asyncio.run(main())
