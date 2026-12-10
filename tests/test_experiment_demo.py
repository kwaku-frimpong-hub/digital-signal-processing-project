import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from dsp_project.audio import read_wav


ROOT = Path(__file__).resolve().parents[1]


def test_quick_experiment_cli(tmp_path):
    output = tmp_path / "experiments"
    process = subprocess.run(
        [sys.executable, "experiments/milestone5.py", "--quick", "--repeats", "1",
         "--output-dir", str(output)],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert process.returncode == 0, process.stderr
    report = json.loads((output / "summary.json").read_text())
    assert len(report["cases"]) == 16
    assert len(report["benchmarks"]) == 4
    assert len(report["small_dft_benchmarks"]) == 2
    assert report["environment"]["python"]
    assert report["seed"] == 2026
    assert (output / "findings.md").exists()
    assert len(list(csv.DictReader((output / "cases.csv").open()))) == 32
    for filename in (
        "filter_tradeoffs.png", "frequency_sweeps.png", "frequency_plans.png",
        "window_responses.png", "convolution_timing.png", "setup_costs.png",
    ):
        assert (output / filename).exists()
    for case in report["cases"]:
        directory = output / case["name"]
        assert (directory / "comparison.png").exists()
        assert json.loads((directory / "metrics.json").read_text()) == case
        assert (directory / "signals.npz").exists()
        if case["expected_problem"]:
            assert case["warnings"]
    gain = report["listening"]["shared_gain"]
    for name in report["listening"]["cases"]:
        with np.load(output / name / "signals.npz") as signals:
            wav = read_wav(output / name / "reference_1.wav")
            np.testing.assert_allclose(
                wav.samples, signals["sender_filtered_1"] * gain, atol=1 / 32768, rtol=0
            )
            case = next(case for case in report["cases"] if case["name"] == name)
            metric = case["channels"][0]
            delay = case["receiver_delay_samples"]
            reference = signals["sender_filtered_1"]
            aligned = signals["recovered_1"][delay:delay + len(reference)]
            assert metric["aligned_rmse_all"] == pytest.approx(
                np.sqrt(np.mean((aligned - reference)**2))
            )


def test_invalid_experiment_duration_fails_before_output(tmp_path):
    process = subprocess.run(
        [sys.executable, "experiments/milestone5.py", "--duration", "0.001",
         "--output-dir", str(tmp_path / "invalid")],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert process.returncode != 0
    assert "N > 400" in process.stderr
    assert not (tmp_path / "invalid").exists()
