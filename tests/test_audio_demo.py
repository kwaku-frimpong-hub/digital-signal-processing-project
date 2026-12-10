"""Exercise the actual command-line workflow, not just individual helpers."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from dsp_project.audio import read_wav, write_wav


ROOT = Path(__file__).resolve().parents[1]


def run_demo(*args):
    return subprocess.run(
        [sys.executable, "experiments/milestone4.py", *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )


def check_exports(output):
    report = json.loads((output / "metrics.json").read_text())
    with np.load(output / "signals.npz") as arrays:
        for branch in (1, 2):
            samples = arrays[f"recovered_{branch}"]
            wav = read_wav(output / f"recovered_{branch}.wav")
            assert wav.sample_rate == report["config"]["sample_rate"]
            np.testing.assert_allclose(
                wav.samples, samples * report["playback_gain"], atol=1 / 32768, rtol=0
            )
        reference = arrays["sender_filtered_1"]
        delay = report["receiver_delay_samples"]
        aligned = arrays["recovered_1"][delay:delay + len(reference)]
        expected_rmse = np.sqrt(np.mean((aligned - reference)**2))
        assert report["channels"][0]["aligned_rmse_all"] == pytest.approx(expected_rmse)
    for filename in report["exports"]:
        wav = read_wav(output / filename)
        assert np.max(np.abs(wav.samples)) <= report["playback_peak_limit"] + 1 / 32768
    assert (output / "audio_comparison.png").exists()
    assert report["metrics_use_unscaled_samples"]
    return report


def test_synthetic_demo(tmp_path):
    output = tmp_path / "synthetic"
    process = run_demo("--duration", 0.05, "--output-dir", output)
    assert process.returncode == 0, process.stderr
    report = check_exports(output)
    assert report["prepared_input_frames"] == 800
    assert len(report["exports"]) == 9


def test_wav_inputs_pad_and_shared_export_gain(tmp_path):
    # High-level constant inputs force export attenuation after summation.
    first, second = tmp_path / "first.wav", tmp_path / "second.wav"
    write_wav(first, np.full(900, 0.9), 16000)
    write_wav(second, np.full(700, 0.9), 16000)
    output = tmp_path / "wav_demo"
    process = run_demo("--input1", first, "--input2", second, "--output-dir", output)
    assert process.returncode == 0, process.stderr
    report = check_exports(output)
    assert report["prepared_input_frames"] == 900
    assert report["playback_gain"] < 1
    with np.load(output / "signals.npz") as arrays:
        np.testing.assert_array_equal(arrays["inputs_2"][700:], 0)
    assert len(read_wav(output / "recovered_aligned_1.wav").samples) == 1000
    assert len(read_wav(output / "recovered_1.wav").samples) == 1100


def test_cli_rejects_missing_partner_rate_mismatch_and_relabeling(tmp_path):
    first, second = tmp_path / "first.wav", tmp_path / "second.wav"
    write_wav(first, np.zeros(400), 16000)
    write_wav(second, np.zeros(400), 8000)
    process = run_demo("--input1", first)
    assert process.returncode != 0
    assert "provide both" in process.stderr
    process = run_demo("--input1", first, "--input2", second)
    assert process.returncode != 0
    assert "sample rates must match" in process.stderr
    process = run_demo("--input1", first, "--input2", first, "--sample-rate", 8000)
    assert process.returncode != 0
    assert "cannot relabel" in process.stderr


def test_cli_never_overwrites_input(tmp_path):
    first = tmp_path / "source_1.wav"
    write_wav(first, np.zeros(400), 16000)
    original = first.read_bytes()
    process = run_demo("--input1", first, "--input2", first, "--output-dir", tmp_path)
    assert process.returncode != 0
    assert "overwrite an input" in process.stderr
    assert first.read_bytes() == original
