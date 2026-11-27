"""Verify AudioSeal watermarks on input and concurrent client outputs."""

import os

import soundfile as sf
import torch

from audioseal import AudioSeal

FILES = (
    "input.wav",  # unwatermarked baseline
    *(f"client_{i}_output.wav" for i in range(1, 11)),
)
SAMPLE_RATE = 16000
DETECTION_THRESHOLD = 0.5


def load_audio(path: str) -> torch.Tensor:
    """Load a WAV as mono float32 tensor shaped (1, 1, samples) at 16 kHz."""
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    wav = torch.from_numpy(audio).view(1, 1, -1)

    if sr != SAMPLE_RATE:
        try:
            import torchaudio

            wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
        except Exception:
            length = int(wav.shape[-1] * SAMPLE_RATE / sr)
            wav = torch.nn.functional.interpolate(
                wav, size=length, mode="linear", align_corners=False
            )
    return wav


def message_to_binary(message: torch.Tensor) -> str:
    bits = message.view(-1).tolist()
    return "".join(str(int(b)) for b in bits)


def message_to_hex(message: torch.Tensor) -> str:
    binary = message_to_binary(message)
    value = int(binary, 2)
    width = max(1, (len(binary) + 3) // 4)
    return f"0x{value:0{width}X}"


def verify_file(path: str, detector: torch.nn.Module, device: torch.device) -> None:
    print(f"File: {path}")
    if not os.path.isfile(path):
        print("  Status: MISSING — skipped")
        print()
        return

    try:
        wav = load_audio(path).to(device)
    except Exception as exc:
        print(f"  Status: FAILED to load ({exc})")
        print()
        return

    with torch.no_grad():
        score, message = detector.detect_watermark(wav, sample_rate=SAMPLE_RATE)

    score = float(score.reshape(-1)[0].item())
    message = message[0].cpu()
    detected = score >= DETECTION_THRESHOLD

    print(f"  Detection score: {score:.4f}")
    print(f"  Watermark detected: {'YES' if detected else 'NO'}")
    print(f"  Decoded message (binary): {message_to_binary(message)}")
    print(f"  Decoded message (hex):    {message_to_hex(message)}")
    print()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = AudioSeal.load_detector("audioseal_detector_streaming")
    detector.eval()
    detector.to(device)

    for path in FILES:
        verify_file(path, detector, device)


if __name__ == "__main__":
    main()
