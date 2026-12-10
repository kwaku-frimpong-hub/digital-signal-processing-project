"""Controlled experiments and timing helpers for Milestone 5.

Numerical measurements never use playback-scaled or quantized audio.
Timings describe these Python/NumPy implementations on the current machine.
"""

from dataclasses import asdict, dataclass, replace
from time import perf_counter_ns
from typing import Callable
import warnings

import numpy as np

from dsp_project.convolution import convolve_dft, convolve_direct, convolve_fft
from dsp_project.filters import lowpass_fir
from dsp_project.pipeline import (
    TransmissionConfig, TransmissionResult, reconstruction_metrics, transmit,
)
from dsp_project.signals import sine_mixture
from dsp_project.transforms import FFTPlan, get_fft_plan, next_power_of_two


@dataclass(frozen=True)
class ExperimentCase:
    name: str
    family: str
    config: TransmissionConfig
    expected_problem: str | None = None
    warnings: tuple[str, ...] = ()


def build_cases() -> list[ExperimentCase]:
    """One-variable-at-a-time sweeps, with explicit unsafe-plan warnings."""
    baseline = TransmissionConfig(convolution_method="fft")
    cases = []
    for window in ("hamming", "rectangular"):
        for taps in (11, 31, 51, 101, 201):
            name = "baseline" if (window, taps) == ("hamming", 101) else f"{window}_{taps}"
            cases.append(ExperimentCase(
                name, "filter", replace(baseline, window=window, num_taps=taps),
            ))
    for cutoff in (600, 1300):
        cases.append(ExperimentCase(
            f"cutoff_{cutoff}", "cutoff", replace(baseline, cutoff_hz=cutoff),
        ))
    for carrier in (4500, 6000):
        cases.append(ExperimentCase(
            f"carrier_{carrier}", "carrier", replace(baseline, carrier_hz=(2000, carrier)),
        ))
    for name, carrier, problem in (
        ("overlap", 2900, "Nominal transmission bands overlap; expect cross-channel leakage."),
        ("aliasing", 7800, "Upper sideband exceeds Nyquist; a self-mixing image folds to baseband."),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            config = replace(baseline, carrier_hz=(2000, carrier), allow_unsafe_bands=True)
        cases.append(ExperimentCase(name, name, config, problem, tuple(str(w.message) for w in caught)))
    return cases


def experiment_signals(sample_rate: float, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """Same four tones for every condition; only the experiment setting changes."""
    return (
        sine_mixture([200, 650], sample_rate, duration, [0.45, 0.25]),
        sine_mixture([450, 850], sample_rate, duration, [0.45, 0.25]),
    )


def filter_diagnostics(coefficients: np.ndarray, config: TransmissionConfig) -> dict:
    """Measure fixed-margin pass/stop bands using our FFT on a dense grid.

    Pass region: [0, cutoff-400] Hz. Stop region: [cutoff+500, Nyquist] Hz.
    The omitted transition interval is intentional. All suite cutoffs support
    these regions; this helper rejects configurations that do not.
    """
    pass_edge = config.cutoff_hz - 400
    stop_edge = config.cutoff_hz + 500
    if pass_edge <= 0 or stop_edge >= config.sample_rate / 2:
        raise ValueError("cutoff leaves no diagnostic pass/stop region")
    length = max(4096, next_power_of_two(len(coefficients)))
    response = np.abs(get_fft_plan(length).fft(np.pad(coefficients, (0, length - len(coefficients)))))
    response = response[:length // 2 + 1]
    frequencies = np.arange(len(response)) * config.sample_rate / length
    stop_gain = float(np.max(response[frequencies >= stop_edge]))
    return {
        "passband_edge_hz": pass_edge,
        "stopband_edge_hz": stop_edge,
        "response_grid_length": length,
        "passband_max_gain_deviation": float(np.max(np.abs(response[frequencies <= pass_edge] - 1))),
        "stopband_max_gain": stop_gain,
        "stopband_attenuation_db": float(-20 * np.log10(max(stop_gain, 1e-15))),
    }


def analyze_case(
    case: ExperimentCase, duration: float
) -> tuple[dict, TransmissionResult]:
    """Measure reconstruction and leakage with two additional single-source runs."""
    config = case.config
    inputs = experiment_signals(config.sample_rate, duration)
    result = transmit(*inputs, config)
    metrics = reconstruction_metrics(result)
    leakages = []
    for active in (0, 1):
        signals = [np.zeros_like(inputs[0]), np.zeros_like(inputs[1])]
        signals[active] = inputs[active]
        single = transmit(*signals, config)
        single_metrics = reconstruction_metrics(single)
        inactive = 1 - active
        # A zero-reference RMSE is simply RMS of the leaked output.
        leakage_rms = single_metrics[inactive]["steady_rmse"]
        source_rms = single_metrics[active]["steady_reference_rms"]
        leakages.append({
            "active_channel": active + 1,
            "measured_channel": inactive + 1,
            "leakage_rms": leakage_rms,
            "source_reference_rms": source_rms,
            "leakage_ratio": leakage_rms / source_rms if source_rms > 0 else None,
            "leakage_db": float(20 * np.log10(max(leakage_rms / source_rms, 1e-15)))
            if source_rms > 0 else None,
        })
    # Separate boundary error, rather than only reporting the aggregate metric.
    for reference, recovered, metric in zip(result.sender_filtered, result.aligned_recovered, metrics):
        start, stop = metric["steady_start"], metric["steady_stop"]
        boundary_error = np.r_[recovered[:start] - reference[:start],
                               recovered[stop:] - reference[stop:]]
        metric["boundary_rmse"] = float(np.sqrt(np.mean(boundary_error**2)))
        metric["boundary_samples"] = len(boundary_error)
    record = {
        "name": case.name, "family": case.family,
        "config": asdict(config),
        "expected_problem": case.expected_problem, "warnings": list(case.warnings),
        "input_frames": len(inputs[0]),
        "duration_seconds": duration,
        "receiver_delay_samples": result.receiver_delay,
        "total_delay_samples": result.total_delay,
        "nominal_positive_bands_hz": [
            [carrier - config.cutoff_hz, carrier + config.cutoff_hz]
            for carrier in config.carrier_hz
        ],
        "channels": metrics, "leakage": leakages,
        "filter": filter_diagnostics(result.coefficients, config),
    }
    return record, result


def measure_runtime(
    operation: Callable, repeats: int = 5, warmups: int = 1
) -> dict:
    """Warm up, then collect independent durations and robust summaries."""
    for value, minimum, name in ((repeats, 1, "repeats"), (warmups, 0, "warmups")):
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    for _ in range(warmups):
        operation()
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        operation()
        samples.append((perf_counter_ns() - start) / 1e9)
    return {
        "samples_seconds": samples,
        "median_seconds": float(np.median(samples)),
        "q25_seconds": float(np.quantile(samples, 0.25)),
        "q75_seconds": float(np.quantile(samples, 0.75)),
        "repeats": repeats, "warmups": warmups,
    }


def benchmark_convolution(
    input_length: int, num_taps: int, seed: int = 2026,
    repeats: int = 5, include_dft: bool = False,
) -> dict:
    """Compare complete linear-convolution calls on the SAME signal/filter.

    Setup measurements construct coefficients and a fresh plan independently.
    Processing uses ready coefficients and a cached plan. FFT processing still
    includes padding, both forward transforms (including the filter transform),
    spectral multiplication, inverse, cropping, and input validation.
    No cached filter spectrum or block convolution is used.
    """
    # next_power_of_two validates input_length before allocating arrays.
    next_power_of_two(input_length)
    if include_dft and input_length + num_taps - 1 > 512:
        raise ValueError("DFT benchmarks are limited to output lengths <= 512")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=input_length)
    h = lowpass_fir(1000, 16000, num_taps)
    output_length = input_length + num_taps - 1
    fft_length = next_power_of_two(output_length)
    filter_setup = measure_runtime(lambda: lowpass_fir(1000, 16000, num_taps), repeats)
    plan_setup = measure_runtime(lambda: FFTPlan(fft_length), repeats)
    get_fft_plan(fft_length)  # Explicitly outside processing measurements.
    backends = {"direct": convolve_direct, "fft": convolve_fft}
    if include_dft:
        backends["dft"] = convolve_dft
    reference = convolve_direct(x, h)
    processing = {}
    errors = {}
    for name, backend in backends.items():
        np.testing.assert_allclose(backend(x, h), reference, atol=1e-10, rtol=1e-10)
        errors[name] = float(np.max(np.abs(backend(x, h) - reference)))
        processing[name] = measure_runtime(lambda: backend(x, h), repeats)
    return {
        "input_length": input_length, "num_taps": num_taps, "seed": seed,
        "sample_rate": 16000, "cutoff_hz": 1000, "window": "hamming",
        "output_length": output_length, "fft_length": fft_length,
        "filter_setup": filter_setup, "fft_plan_setup": plan_setup,
        "processing": processing, "max_abs_errors": errors,
        "direct_over_fft_median_ratio": processing["direct"]["median_seconds"]
        / processing["fft"]["median_seconds"],
    }
