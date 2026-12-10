import struct
import wave

import numpy as np
import pytest

from dsp_project.audio import WavAudio, playback_gain, prepare_audio_pair, read_wav, write_wav


def pcm_fixture(path, values, width, channels=1, rate=16000):
    """Write exact PCM fixtures independently of the production WAV exporter."""
    values = np.asarray(values, dtype=np.int64)
    if width == 1:
        raw = values.astype(np.uint8).tobytes()
    elif width == 3:
        raw = b"".join(int(value).to_bytes(3, "little", signed=True) for value in values.flat)
    else:
        raw = values.astype(f"<i{width}").tobytes()
    with wave.open(str(path), "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(width)
        target.setframerate(rate)
        target.writeframes(raw)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_decode_integer_formats(tmp_path, width):
    path = tmp_path / "input.wav"
    scale = 2 ** (8 * width - 1)
    values = [0, scale, 2 * scale - 1] if width == 1 else [-scale, 0, scale - 1]
    pcm_fixture(path, values, width)
    audio = read_wav(path)
    np.testing.assert_array_equal(audio.samples, [-1, 0, (scale - 1) / scale])
    assert audio.sample_rate == 16000
    assert audio.source_channels == 1
    assert audio.sample_width_bytes == width


def test_stereo_policy(tmp_path):
    path = tmp_path / "stereo.wav"
    pcm_fixture(path, [[16384, -16384], [8192, 8192]], 2, channels=2)
    np.testing.assert_array_equal(read_wav(path).samples, [0, 0.25])
    np.testing.assert_array_equal(read_wav(path, "first").samples, [0.5, 0.25])
    assert read_wav(path).source_channels == 2
    with pytest.raises(ValueError, match="stereo"):
        read_wav(path, "unknown")


def test_wav_round_trip_including_extrema_and_no_mutation(tmp_path):
    samples = np.r_[[-1, 0, 1], np.random.default_rng(2026).uniform(-1, 1, 100)]
    original = samples.copy()
    path = tmp_path / "roundtrip.wav"
    write_wav(path, samples, 22050)
    audio = read_wav(path)
    assert audio.sample_rate == 22050
    assert audio.source_channels == 1
    assert audio.sample_width_bytes == 2
    np.testing.assert_allclose(audio.samples, samples, atol=1 / 32768, rtol=0)
    np.testing.assert_array_equal(samples, original)


@pytest.mark.parametrize("bad", [[1.001], [-1.001], [], [np.nan], [1j]])
def test_invalid_export_samples(tmp_path, bad):
    with pytest.raises(ValueError):
        write_wav(tmp_path / "bad.wav", bad, 16000)
    assert not (tmp_path / "bad.wav").exists()


@pytest.mark.parametrize("rate", [0, -1, 16000.5, True])
def test_invalid_export_rate(tmp_path, rate):
    with pytest.raises(ValueError):
        write_wav(tmp_path / "bad.wav", [0], rate)


def test_empty_multichannel_and_malformed_wav_rejected(tmp_path):
    path = tmp_path / "bad.wav"
    pcm_fixture(path, [], 2)
    with pytest.raises(ValueError, match="samples"):
        read_wav(path)
    pcm_fixture(path, [0, 0, 0], 2, channels=3)
    with pytest.raises(ValueError, match="mono or stereo"):
        read_wav(path)
    path.write_bytes(b"not a wav")
    with pytest.raises(ValueError, match="malformed"):
        read_wav(path)


def test_truncated_wav_rejected(tmp_path):
    path = tmp_path / "truncated.wav"
    pcm_fixture(path, [0, 1, 2, 3], 2)
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError, match="truncated"):
        read_wav(path)


@pytest.mark.parametrize("format_code", [3, 6])
def test_float_and_compressed_wav_rejected(tmp_path, format_code):
    # Format 3 is IEEE float; format 6 is A-law. Neither is integer PCM.
    path = tmp_path / "unsupported.wav"
    fmt = struct.pack("<HHIIHH", format_code, 1, 16000, 64000, 4, 32)
    body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", 4) + b"\x00" * 4
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    with pytest.raises(ValueError, match="unsupported"):
        read_wav(path)


@pytest.mark.parametrize("policy", ["pad", "trim", "strict"])
def test_audio_pair_length_policies(policy):
    first = WavAudio(np.array([1.0, 0.5, 0.2]), 16000, 1, 2)
    second = WavAudio(np.array([-0.5, -0.2]), 16000, 1, 2)
    if policy == "strict":
        with pytest.raises(ValueError, match="equal lengths"):
            prepare_audio_pair(first, second, policy)
        return
    x, y = prepare_audio_pair(first, second, policy)
    np.testing.assert_array_equal(x, first.samples if policy == "pad" else first.samples[:2])
    np.testing.assert_array_equal(y, [-0.5, -0.2, 0] if policy == "pad" else second.samples)
    x[0] = 0
    assert first.samples[0] == 1


def test_pair_rate_mismatch_and_invalid_policy():
    first = WavAudio(np.ones(3), 16000, 1, 2)
    second = WavAudio(np.ones(3), 8000, 1, 2)
    with pytest.raises(ValueError, match="sample rates must match"):
        prepare_audio_pair(first, second)
    with pytest.raises(ValueError, match="length_policy"):
        prepare_audio_pair(first, first, "unknown")
    x, y = prepare_audio_pair(first, first, "strict")
    np.testing.assert_array_equal(x, y)


def test_playback_gain_shared_and_attenuation_only():
    signals = [np.array([2.0, -1]), np.array([0.5])]
    gain = playback_gain(signals)
    assert gain == pytest.approx(0.475)
    assert max(np.max(np.abs(x * gain)) for x in signals) == pytest.approx(0.95)
    assert signals[0][0] == 2
    assert playback_gain([np.zeros(2)]) == 1
    assert playback_gain([np.array([0.1])]) == 1


@pytest.mark.parametrize("peak", [0, -1, 1.1, np.nan])
def test_invalid_playback_peak(peak):
    with pytest.raises(ValueError):
        playback_gain([np.ones(2)], peak)


def test_empty_playback_group():
    with pytest.raises(ValueError):
        playback_gain([])
