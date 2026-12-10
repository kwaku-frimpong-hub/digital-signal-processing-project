"""Uncompressed PCM WAV I/O, explicit clip preparation, and playback gain.

Internal samples are floating point. No resampling, automatic clipping, or
per-file normalization is performed. WAV export uses mono signed 16-bit PCM.
"""

from dataclasses import dataclass
from pathlib import Path
import wave

import numpy as np

from dsp_project.modulation import real_samples


@dataclass
class WavAudio:
    """Decoded mono samples with the original file's format metadata."""

    samples: np.ndarray
    sample_rate: int
    source_channels: int
    sample_width_bytes: int


def read_wav(path: str | Path, stereo: str = "mean") -> WavAudio:
    """Read mono/stereo 8-, 16-, 24-, or 32-bit integer PCM WAV.

    Stereo policy is either arithmetic channel mean or first (left) channel.
    Opposite-phase stereo can cancel under mean: use first when appropriate.
    Float/compressed WAV and more than two channels are explicitly unsupported.
    Integer decoding scales by 2**(bits-1); unsigned 8-bit PCM is centered at 128.
    """
    if stereo not in ("mean", "first"):
        raise ValueError("stereo must be 'mean' or 'first'")
    try:
        with wave.open(str(path), "rb") as source:
            channels = source.getnchannels()
            width = source.getsampwidth()
            sample_rate = source.getframerate()
            frames = source.getnframes()
            if source.getcomptype() != "NONE":
                raise ValueError("only uncompressed integer PCM WAV is supported")
            if channels not in (1, 2):
                raise ValueError("only mono or stereo WAV is supported")
            if width not in (1, 2, 3, 4):
                raise ValueError("only 8-, 16-, 24-, or 32-bit PCM WAV is supported")
            if frames < 1 or sample_rate < 1:
                raise ValueError("WAV must have samples and a positive sample rate")
            raw = source.readframes(frames)
    except (wave.Error, EOFError) as error:
        raise ValueError(f"unsupported or malformed PCM WAV: {error}") from error
    if len(raw) != frames * channels * width:
        raise ValueError("truncated WAV sample data")

    if width == 1:
        decoded = (np.frombuffer(raw, dtype=np.uint8).astype(float) - 128) / 128
    elif width == 3:
        # Little-endian 24-bit values need manual packing and sign extension.
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        integers = octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)
        integers = np.where(integers & 0x800000, integers - 0x1000000, integers)
        decoded = integers.astype(float) / 2**23
    else:
        decoded = np.frombuffer(raw, dtype=f"<i{width}").astype(float) / 2 ** (8 * width - 1)
    channels_array = decoded.reshape(-1, channels)
    mono = channels_array.mean(axis=1) if stereo == "mean" else channels_array[:, 0]
    return WavAudio(mono.copy(), sample_rate, channels, width)


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write mono PCM16 without implicit normalization.

    Reject values outside [-1, 1] instead of silently clipping. Exact +1 maps
    to 32767 (the largest PCM16 value); -1 maps to -32768. Quantization error
    is at most one PCM16 step, 1/32768. Parent directories must already exist.
    """
    values = real_samples(samples)
    if (
        not isinstance(sample_rate, int)
        or isinstance(sample_rate, bool)
        or sample_rate < 1
    ):
        raise ValueError("WAV sample_rate must be a positive integer")
    if np.max(np.abs(values)) > 1:
        raise ValueError("WAV samples exceed [-1, 1]; apply an explicit playback gain")
    pcm = np.clip(np.rint(values * 32768), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(pcm.tobytes())


def prepare_audio_pair(
    first: WavAudio, second: WavAudio, length_policy: str = "pad"
) -> tuple[np.ndarray, np.ndarray]:
    """Require equal sample rates; pad, trim, or strictly check input lengths.

    pad: append silence to the shorter clip, preserving both complete clips.
    trim: retain only the common duration.
    strict: reject unequal lengths.
    Sample-rate conversion is never performed or simulated by relabeling.
    """
    if first.sample_rate != second.sample_rate:
        raise ValueError(
            f"sample rates must match ({first.sample_rate} != {second.sample_rate}); "
            "resampling is not implemented"
        )
    if length_policy not in ("pad", "trim", "strict"):
        raise ValueError("length_policy must be 'pad', 'trim', or 'strict'")
    x, y = real_samples(first.samples), real_samples(second.samples)
    if length_policy == "strict" and len(x) != len(y):
        raise ValueError("strict length policy requires equal lengths")
    length = min(len(x), len(y)) if length_policy == "trim" else max(len(x), len(y))
    return tuple(np.pad(values[:length], (0, max(0, length - len(values)))) for values in (x, y))


def playback_gain(signals: list[np.ndarray], peak_limit: float = 0.95) -> float:
    """One shared attenuation-only gain for a group of listening exports.

    Apply this only to exported copies, never the numerical pipeline/reference.
    A shared gain preserves amplitude relationships across source and output.
    """
    if not np.isfinite(peak_limit) or not 0 < peak_limit <= 1:
        raise ValueError("peak_limit must be in (0, 1]")
    if len(signals) == 0:
        raise ValueError("provide at least one signal")
    peak = max(float(np.max(np.abs(real_samples(x)))) for x in signals)
    return min(1.0, peak_limit / peak) if peak else 1.0
