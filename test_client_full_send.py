"""50 concurrent clients: each sends the full PCM payload in ONE WebSocket message."""

from __future__ import annotations

import asyncio
import statistics
import time
import traceback
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import soundfile as sf
import websockets

INPUT_FILE = "input.wav"
WS_URL = "ws://localhost:8000/ws/watermark"
NUM_CLIENTS = 40
SAMPLE_RATE = 16000
EXPECTED_MESSAGE_HEX = "0x0000"
DETECTION_THRESHOLD = 0.5


def load_pcm(path: str) -> np.ndarray:
    """Same PCM prep as test_client.py: mono int16 @ 16 kHz."""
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


@dataclass
class ClientResult:
    client_id: int
    success: bool
    failure: str = ""
    input_duration: float = 0.0
    output_duration: float = 0.0
    audio_messages_sent: int = 0
    response_messages: int = 0
    connect_s: float = 0.0
    send_s: float = 0.0
    wait_s: float = 0.0  # server processing / receive wait after send
    total_s: float = 0.0  # send start → last response byte
    output_file: str = ""


async def run_client(
    client_id: int,
    pcm: np.ndarray,
    barrier: asyncio.Barrier,
    output_file: str,
) -> ClientResult:
    input_duration = len(pcm) / SAMPLE_RATE
    payload = pcm.tobytes()
    received: List[bytes] = []
    result = ClientResult(
        client_id=client_id,
        success=False,
        input_duration=input_duration,
        output_file=output_file,
    )

    print(f"[full_send_{client_id}] Connecting to {WS_URL}...")
    t_conn0 = time.perf_counter()
    try:
        ws = await websockets.connect(WS_URL, max_size=None)
    except Exception as exc:
        result.failure = f"connect failed: {exc}"
        print(f"[full_send_{client_id}] Success: NO ({result.failure})")
        traceback.print_exc()
        try:
            await barrier.abort()
        except Exception:
            pass
        return result

    result.connect_s = time.perf_counter() - t_conn0
    print(
        f"[full_send_{client_id}] CONNECTED "
        f"(connect={result.connect_s*1000:.1f} ms)"
    )

    t_last_rx: Optional[float] = None

    async def receiver() -> None:
        nonlocal t_last_rx
        while True:
            try:
                message = await ws.recv()
                if isinstance(message, bytes):
                    received.append(message)
                    t_last_rx = time.perf_counter()
            except websockets.exceptions.ConnectionClosed:
                break

    recv_task = asyncio.create_task(receiver())

    try:
        await barrier.wait()

        t_send0 = time.perf_counter()
        await ws.send(payload)  # ONE binary message: entire audio
        result.audio_messages_sent = 1
        result.send_s = time.perf_counter() - t_send0

        t_wait0 = time.perf_counter()
        await ws.send("EOS")  # same completion protocol as test_client.py
        await recv_task
        t_done = t_last_rx if t_last_rx is not None else time.perf_counter()

        result.wait_s = t_done - t_wait0
        result.total_s = t_done - t_send0
        result.response_messages = len(received)

        if not received:
            result.failure = "no watermarked audio received"
            print(f"[full_send_{client_id}] Success: NO ({result.failure})")
            return result

        output_pcm = np.frombuffer(b"".join(received), dtype=np.int16)
        result.output_duration = len(output_pcm) / SAMPLE_RATE
        sf.write(output_file, output_pcm, SAMPLE_RATE, subtype="PCM_16")
        result.success = True

        print(f"[full_send_{client_id}] Success: YES")
        print(f"[full_send_{client_id}] Audio messages sent: {result.audio_messages_sent}")
        print(f"[full_send_{client_id}] Response messages: {result.response_messages}")
        print(f"[full_send_{client_id}] Input duration: {result.input_duration:.2f}s")
        print(f"[full_send_{client_id}] Output duration: {result.output_duration:.2f}s")
        print(f"[full_send_{client_id}] Connect time: {result.connect_s*1000:.1f} ms")
        print(f"[full_send_{client_id}] Send time (full audio): {result.send_s*1000:.1f} ms")
        print(f"[full_send_{client_id}] Wait for server/response: {result.wait_s*1000:.1f} ms")
        print(f"[full_send_{client_id}] Total request duration: {result.total_s*1000:.1f} ms")
        print(f"[full_send_{client_id}] Output saved: {output_file}")
        return result

    except Exception as exc:
        result.failure = str(exc)
        print(f"[full_send_{client_id}] Success: NO ({exc})")
        traceback.print_exc()
        return result
    finally:
        try:
            await ws.close()
        except Exception:
            pass
        if not recv_task.done():
            recv_task.cancel()
            try:
                await recv_task
            except asyncio.CancelledError:
                pass


def percentile(values: List[float], p: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def verify_outputs(paths: List[str]) -> None:
    """Reuse verify_watermark helpers without modifying that file."""
    import torch
    from audioseal import AudioSeal

    from verify_watermark import (
        load_audio,
        message_to_binary,
        message_to_hex,
    )

    print()
    print("=== Watermark verification ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = AudioSeal.load_detector("audioseal_detector_streaming")
    detector.eval()
    detector.to(device)

    for path in paths:
        print(f"File: {path}")
        try:
            wav = load_audio(path).to(device)
        except Exception as exc:
            print(f"  Status: FAILED to load ({exc})")
            print(f"  Pass/fail: FAIL")
            print()
            continue

        with torch.no_grad():
            score, message = detector.detect_watermark(wav, sample_rate=SAMPLE_RATE)

        score_f = float(score.reshape(-1)[0].item())
        msg = message[0].cpu()
        detected = score_f >= DETECTION_THRESHOLD
        hex_msg = message_to_hex(msg)
        passed = detected and hex_msg.upper() == EXPECTED_MESSAGE_HEX.upper()

        print(f"  Detection score: {score_f:.4f}")
        print(f"  Watermark detected: {'YES' if detected else 'NO'}")
        print(f"  Decoded message (binary): {message_to_binary(msg)}")
        print(f"  Decoded message (hex):    {hex_msg}")
        print(f"  Pass/fail: {'PASS' if passed else 'FAIL'}")
        print()


async def main() -> None:
    pcm = load_pcm(INPUT_FILE)
    barrier = asyncio.Barrier(NUM_CLIENTS)
    output_paths = [f"full_send_{i}_output.wav" for i in range(1, NUM_CLIENTS + 1)]

    print(f"Starting {NUM_CLIENTS}-client FULL-SEND concurrency test...")
    print(f"Input: {INPUT_FILE} ({len(pcm) / SAMPLE_RATE:.2f}s mono PCM16 @ {SAMPLE_RATE} Hz)")
    print("Each client sends the ENTIRE audio in ONE binary WebSocket message, then EOS.")
    print()

    t0 = time.perf_counter()
    results: List[ClientResult] = await asyncio.gather(
        *[
            run_client(i, pcm, barrier, output_paths[i - 1])
            for i in range(1, NUM_CLIENTS + 1)
        ]
    )
    wall_s = time.perf_counter() - t0

    successes = [r for r in results if r.success]
    failures = [r for r in results if not r.success]
    latencies = [r.total_s for r in successes]
    wait_times = [r.wait_s for r in successes]
    send_times = [r.send_s for r in successes]

    print()
    print("=== Full-send concurrency summary ===")
    print(f"Total clients: {NUM_CLIENTS}")
    print(f"Successful clients: {len(successes)}")
    print(f"Failed clients: {len(failures)}")
    print(f"Total benchmark wall-clock duration: {wall_s:.3f}s")
    if wall_s > 0:
        print(f"Requests per second (successful / wall): {len(successes) / wall_s:.3f}")

    if successes:
        fastest = min(successes, key=lambda r: r.total_s)
        slowest = max(successes, key=lambda r: r.total_s)
        print()
        print("--- Latency (total request: send start → last response byte) ---")
        print(f"Average: {statistics.mean(latencies)*1000:.1f} ms")
        print(f"Median:  {statistics.median(latencies)*1000:.1f} ms")
        print(f"P95:     {percentile(latencies, 95)*1000:.1f} ms")
        print(
            f"Fastest: {fastest.total_s*1000:.1f} ms (client {fastest.client_id})"
        )
        print(
            f"Slowest: {slowest.total_s*1000:.1f} ms (client {slowest.client_id})"
        )
        print()
        print("--- Send time (full audio, one message) ---")
        print(f"Average: {statistics.mean(send_times)*1000:.1f} ms")
        print(f"Median:  {statistics.median(send_times)*1000:.1f} ms")
        print()
        print("--- Wait for server / response (after send → last byte) ---")
        print(f"Average: {statistics.mean(wait_times)*1000:.1f} ms")
        print(f"Median:  {statistics.median(wait_times)*1000:.1f} ms")
        print(f"P95:     {percentile(wait_times, 95)*1000:.1f} ms")

    print()
    print("--- Per-client ---")
    for r in results:
        one_msg = "YES" if r.audio_messages_sent == 1 else f"NO ({r.audio_messages_sent})"
        print(
            f"client {r.client_id}: success={r.success} "
            f"one_audio_msg={one_msg} "
            f"out={r.output_duration:.2f}s "
            f"connect={r.connect_s*1000:.1f}ms "
            f"send={r.send_s*1000:.1f}ms "
            f"wait={r.wait_s*1000:.1f}ms "
            f"total={r.total_s*1000:.1f}ms"
            + (f" err={r.failure}" if r.failure else "")
        )

    ok_paths = [r.output_file for r in successes]
    if ok_paths:
        verify_outputs(ok_paths)
    else:
        print()
        print("=== Watermark verification ===")
        print("Skipped — no successful outputs.")


if __name__ == "__main__":
    asyncio.run(main())
