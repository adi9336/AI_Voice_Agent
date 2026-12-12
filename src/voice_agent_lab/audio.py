"""Core PCM audio utilities for voice agent capture, DSP checks, and playback."""

from __future__ import annotations

import io
import math
import wave
import numpy as np

SAMPLE_RATE: int = 16_000
CHANNELS: int = 1
SAMPLE_WIDTH_BYTES: int = 2  # Signed 16-bit little-endian PCM
VAD_FRAME_SAMPLES: int = 512  # 32 ms at 16 kHz (matches Silero VAD window)
VAD_FRAME_BYTES: int = VAD_FRAME_SAMPLES * SAMPLE_WIDTH_BYTES


def pcm16_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert raw PCM16 little-endian bytes to normalized float32 in [-1.0, 1.0]."""
    if not pcm_bytes:
        return np.empty(0, dtype=np.float32)
    samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32)
    return samples / 32768.0


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    """Convert normalized float32 audio in [-1.0, 1.0] to PCM16 little-endian bytes."""
    if audio.size == 0:
        return b""
    clipped = np.clip(audio, -1.0, 1.0)
    int16 = (clipped * 32767.0).astype("<i2")
    return int16.tobytes()


def compute_rms_dbfs(pcm_bytes: bytes) -> tuple[float, float]:
    """Return (rms, dbfs) for a PCM16 buffer. Silence maps to (0.0, -96.0)."""
    samples = pcm16_to_float32(pcm_bytes)
    if samples.size == 0:
        return 0.0, -96.0
    rms = float(np.sqrt(np.mean(np.square(samples))))
    if rms < 1e-5:
        return rms, -96.0
    dbfs = 20.0 * math.log10(rms)
    return rms, max(-96.0, dbfs)


def frame_duration_ms(num_bytes: int, sample_rate: int = SAMPLE_RATE) -> float:
    """Calculate audio duration in milliseconds for a mono PCM16 byte buffer."""
    num_samples = num_bytes / SAMPLE_WIDTH_BYTES
    return (num_samples / sample_rate) * 1000.0


def generate_sine_pcm16(
    freq_hz: float = 440.0,
    duration_ms: int = 250,
    sample_rate: int = SAMPLE_RATE,
    amplitude: float = 0.2,
) -> bytes:
    """Generate a smooth sine wave tone in PCM16 for transport latency verification."""
    num_samples = int(sample_rate * (duration_ms / 1000.0))
    t = np.arange(num_samples, dtype=np.float32) / sample_rate
    wave = amplitude * np.sin(2.0 * np.pi * freq_hz * t)
    # Apply a 10ms fade-in/out to prevent speaker clicks.
    fade_samples = min(int(sample_rate * 0.01), num_samples // 2)
    if fade_samples > 0:
        ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        wave[:fade_samples] *= ramp
        wave[-fade_samples:] *= ramp[::-1]
    return float32_to_pcm16(wave)


def resample_float32(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample mono float32 audio with anti-aliased low-pass filtering when downsampling."""
    if src_rate == dst_rate or audio.size == 0:
        return audio

    filtered = audio
    if dst_rate < src_rate and audio.size >= 16:
        # Apply a 31-tap Hann-windowed sinc low-pass filter before decimation to prevent aliasing.
        cutoff = 0.45 * (dst_rate / src_rate)  # cycles per input sample (< 0.5)
        taps = 31
        n = np.arange(taps, dtype=np.float32) - (taps - 1) / 2.0
        sinc = (2.0 * cutoff) * np.sinc(2.0 * cutoff * n).astype(np.float32)
        window = np.hanning(taps).astype(np.float32)
        kernel = (sinc * window).astype(np.float32)
        kernel /= np.sum(kernel)
        filtered = np.convolve(audio, kernel, mode="same").astype(np.float32)

    dst_len = max(1, int(round(filtered.size * (dst_rate / src_rate))))
    src_positions = np.linspace(0.0, filtered.size - 1, num=dst_len, dtype=np.float32)
    return np.interp(src_positions, np.arange(filtered.size, dtype=np.float32), filtered).astype(
        np.float32
    )


def resample_pcm16(pcm_bytes: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Resample mono PCM16 bytes between sample rates (e.g. 24 kHz TTS -> 16 kHz wire)."""
    if src_rate == dst_rate or not pcm_bytes:
        return pcm_bytes
    floats = pcm16_to_float32(pcm_bytes)
    resampled = resample_float32(floats, src_rate, dst_rate)
    return float32_to_pcm16(resampled)


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Wrap raw mono PCM16 bytes in a standard RIFF WAV container for HTTP STT APIs."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH_BYTES)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()
