"""Audio sources. Both yield overlapping windows; nothing here touches the disk."""

from __future__ import annotations

import logging
import queue
import subprocess
import time
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .classify import HOP, SAMPLE_RATE, WINDOW

log = logging.getLogger(__name__)

STALL_SECONDS = 10
SILENCE_WARNING_SECONDS = 30


class CaptureError(Exception):
    pass


@dataclass
class Window:
    start: float  # Unix seconds
    samples: np.ndarray  # float32, WINDOW long, -1..1

    @property
    def end(self) -> float:
        return self.start + WINDOW / SAMPLE_RATE


class Decimator:
    """Streaming low-pass and downsample by a whole factor (48 kHz -> 16 kHz)."""

    def __init__(self, factor: int):
        self.factor = factor
        taps = 32 * factor + 1
        n = np.arange(taps) - (taps - 1) / 2
        kernel = np.sinc(n * 0.9 / factor) * np.hamming(taps)
        self._kernel = (kernel / kernel.sum()).astype(np.float32)
        self._tail = np.zeros(taps - 1, np.float32)

    def __call__(self, block: np.ndarray) -> np.ndarray:
        """Block length must be a multiple of the factor."""
        if self.factor == 1:
            return block
        joined = np.concatenate([self._tail, block])
        self._tail = joined[len(block) :]
        return np.convolve(joined, self._kernel, "valid")[:: self.factor]


def microphone(device: str | int = "") -> Iterator[Window]:
    """Yield windows from a live microphone until the caller stops iterating."""
    try:
        import sounddevice as sd
    except OSError as e:
        raise CaptureError(
            "PortAudio is missing. On Raspberry Pi OS / Debian: sudo apt install libportaudio2"
        ) from e

    source = None if device == "" else device  # None is the system default
    factor = _pick_rate(sd, source)
    blocks: queue.Queue = queue.Queue(maxsize=60)

    def on_audio(data, frames, when, status):
        if status:
            log.warning("audio input: %s", status)
        try:
            blocks.put_nowait((time.time(), data[:, 0].copy()))
        except queue.Full:
            pass  # the resulting gap is visible in the timestamps

    decimate = Decimator(factor)
    buffer = np.zeros(0, np.float32)
    last_end = None
    quiet_since: float | None = None
    warned = False

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE * factor,
            blocksize=HOP * factor,
            device=source,
            channels=1,
            dtype="float32",
            callback=on_audio,
        ):
            while True:
                try:
                    end, block = blocks.get(timeout=STALL_SECONDS)
                except queue.Empty:
                    raise CaptureError(
                        f"no audio for {STALL_SECONDS} s, was the microphone unplugged?"
                    ) from None

                # A muted mic, or one macOS denies access to, delivers exact zeros.
                if block.any():
                    quiet_since, warned = None, False
                else:
                    quiet_since = quiet_since or end
                    if not warned and end - quiet_since >= SILENCE_WARNING_SECONDS:
                        log.warning(
                            "the microphone delivers pure digital silence: "
                            "check that it is not muted and that access is allowed"
                        )
                        warned = True

                if last_end is not None and abs(end - last_end) > 2:
                    buffer = buffer[:0]  # lost audio: do not splice across the gap
                last_end = end
                buffer = np.concatenate([buffer, decimate(block)])[-WINDOW:]
                if len(buffer) == WINDOW:
                    yield Window(end - WINDOW / SAMPLE_RATE, buffer)
    except sd.PortAudioError as e:
        raise CaptureError(f"microphone error: {e}") from e


def _pick_rate(sd, device) -> int:
    """16 kHz if the device takes it, else 48 or 32 kHz to be downsampled here."""
    error = None
    for factor in (1, 3, 2):
        try:
            sd.check_input_settings(
                device=device, channels=1, dtype="float32", samplerate=SAMPLE_RATE * factor
            )
            return factor
        except (sd.PortAudioError, ValueError) as e:
            error = error or e
    raise CaptureError(f"cannot open the microphone: {error}. Try `barklog devices`.")


def list_devices() -> str:
    try:
        import sounddevice as sd
    except OSError as e:
        raise CaptureError("PortAudio is missing: sudo apt install libportaudio2") from e
    rows = [
        f"{i:3}  {d['name']}" + ("  (default)" if i == sd.default.device[0] else "")
        for i, d in enumerate(sd.query_devices())
        if d["max_input_channels"] > 0
    ]
    return "\n".join(rows) or "No microphones found."


def audio_file(path: Path, start: float = 0.0) -> Iterator[Window]:
    """Yield windows from a recording. Anything but 16 kHz mono WAV needs ffmpeg."""
    samples = _read(path)
    if len(samples) < WINDOW:
        samples = np.pad(samples, (0, WINDOW - len(samples)))
    remainder = (len(samples) - WINDOW) % HOP
    if remainder:
        samples = np.pad(samples, (0, HOP - remainder))
    for offset in range(0, len(samples) - WINDOW + 1, HOP):
        yield Window(start + offset / SAMPLE_RATE, samples[offset : offset + WINDOW])


def _read(path: Path) -> np.ndarray:
    if not path.is_file():
        raise CaptureError(f"no such file: {path}")
    try:
        with wave.open(str(path), "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (SAMPLE_RATE, 1, 2):
                pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2")
                return pcm.astype(np.float32) / 32768
    except (wave.Error, EOFError):
        pass
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path.absolute())]
    command += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    try:
        out = subprocess.run(command, capture_output=True, check=True).stdout
    except FileNotFoundError:
        raise CaptureError("reading this file format needs ffmpeg, please install it") from None
    except subprocess.CalledProcessError as e:
        raise CaptureError(f"cannot read {path}: {e.stderr.decode().strip()}") from e
    return np.frombuffer(out, "<f4")


def write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
