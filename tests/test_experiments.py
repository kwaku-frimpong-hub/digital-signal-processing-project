import numpy as np
import pytest

import dsp_project.experiments as experiments
from dsp_project.experiments import (
    analyze_case, benchmark_convolution, build_cases, measure_runtime,
)


@pytest.fixture(scope="module")
def analyzed():
    cases = {case.name: case for case in build_cases()}
    return {
        name: analyze_case(cases[name], 0.12)[0]
        for name in ("baseline", "overlap", "aliasing", "hamming_11", "hamming_201")
    }


def test_case_design_and_explicit_failure_warnings():
    cases = build_cases()
    assert len(cases) == 16
    assert len({case.name for case in cases}) == 16
    baseline = next(case for case in cases if case.name == "baseline")
    for case in cases:
        assert case.config.convolution_method == "fft"
        if case.expected_problem:
            assert case.config.allow_unsafe_bands
            assert case.warnings
        else:
            assert not case.warnings
        if case.family == "cutoff":
            assert case.config.carrier_hz == baseline.config.carrier_hz
            assert case.config.num_taps == baseline.config.num_taps
        if case.family == "carrier":
            assert case.config.cutoff_hz == baseline.config.cutoff_hz
            assert case.config.carrier_hz[0] == baseline.config.carrier_hz[0]


def test_deliberate_failures_are_measured_not_just_labeled(analyzed):
    baseline, overlap, aliasing = (analyzed[name] for name in ("baseline", "overlap", "aliasing"))
    assert max(x["steady_relative_rmse"] for x in baseline["channels"]) < 0.1
    assert max(x["leakage_ratio"] for x in overlap["leakage"]) > 10 * max(
        x["leakage_ratio"] for x in baseline["leakage"]
    )
    assert aliasing["channels"][1]["steady_relative_rmse"] > 10 * baseline["channels"][1]["steady_relative_rmse"]
    assert max(band[1] for band in aliasing["nominal_positive_bands_hz"]) > 8000


def test_more_taps_improve_this_controlled_example(analyzed):
    short, long = analyzed["hamming_11"], analyzed["hamming_201"]
    assert long["filter"]["stopband_attenuation_db"] > short["filter"]["stopband_attenuation_db"]
    assert max(x["steady_relative_rmse"] for x in long["channels"]) < max(
        x["steady_relative_rmse"] for x in short["channels"]
    )


def test_aggregate_error_matches_boundary_and_interior_partition(analyzed):
    for record in analyzed.values():
        length = record["input_frames"] + record["config"]["num_taps"] - 1
        for channel in record["channels"]:
            steady_count = channel["steady_stop"] - channel["steady_start"]
            assert steady_count + channel["boundary_samples"] == length
            weighted_mse = (
                channel["steady_rmse"]**2 * steady_count
                + channel["boundary_rmse"]**2 * channel["boundary_samples"]
            ) / length
            assert weighted_mse == pytest.approx(channel["aligned_rmse_all"]**2)


def test_metrics_deterministic_for_fixed_settings():
    baseline = next(case for case in build_cases() if case.name == "baseline")
    first, _ = analyze_case(baseline, 0.05)
    second, _ = analyze_case(baseline, 0.05)
    assert first == second


def test_runtime_warmup_and_robust_statistics(monkeypatch):
    ticks = iter([0, 20, 30, 70, 100, 160])
    monkeypatch.setattr(experiments, "perf_counter_ns", lambda: next(ticks))
    calls = []
    result = measure_runtime(lambda: calls.append(1), repeats=3, warmups=2)
    assert len(calls) == 5
    np.testing.assert_allclose(result["samples_seconds"], [2e-8, 4e-8, 6e-8])
    assert result["median_seconds"] == pytest.approx(4e-8)
    assert result["q25_seconds"] == pytest.approx(3e-8)
    assert result["q75_seconds"] == pytest.approx(5e-8)


@pytest.mark.parametrize("repeats,warmups", [(0, 1), (2, -1), (1.5, 0), (True, 1)])
def test_invalid_timing_settings(repeats, warmups):
    with pytest.raises(ValueError):
        measure_runtime(lambda: None, repeats, warmups)


def test_small_benchmark_equivalence_and_separate_setup():
    row = benchmark_convolution(64, 11, repeats=2, include_dft=True)
    assert row["output_length"] == 74
    assert row["fft_length"] == 128
    assert set(row["processing"]) == {"direct", "fft", "dft"}
    assert max(row["max_abs_errors"].values()) < 1e-10
    for stats in list(row["processing"].values()) + [row["filter_setup"], row["fft_plan_setup"]]:
        assert len(stats["samples_seconds"]) == 2
        assert stats["warmups"] == 1
        assert stats["median_seconds"] > 0


def test_dft_benchmark_size_guard():
    with pytest.raises(ValueError, match="limited"):
        benchmark_convolution(513, 11, repeats=1, include_dft=True)
