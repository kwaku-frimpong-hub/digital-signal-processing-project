"""Reproduce the project's controlled experiments, charts, audio, and timings."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dsp_project.audio import playback_gain, write_wav
from dsp_project.experiments import analyze_case, benchmark_convolution, build_cases
from dsp_project.plotting import plot_filter_response, plot_spectrum


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_case(directory, record, result):
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / "metrics.json", record)
    arrays = {"coefficients": result.coefficients, "transmitted": result.transmitted}
    for name in ("inputs", "sender_filtered", "modulated", "demodulated", "recovered"):
        for branch, values in enumerate(getattr(result, name), start=1):
            arrays[f"{name}_{branch}"] = values
    np.savez(directory / "signals.npz", **arrays)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for branch in range(2):
        ax = axes[0, branch]
        # A stable interior interval makes distortion, not initial delay, visible.
        delay = result.receiver_delay
        start = record["channels"][branch]["steady_start"]
        stop = min(start + 320, record["channels"][branch]["steady_stop"])
        times = np.arange(start, stop) / result.config.sample_rate
        ax.plot(times, result.sender_filtered[branch][start:stop], label="Sender-filtered")
        ax.plot(times, result.aligned_recovered[branch][start:stop], label="Aligned recovery")
        ax.set_title(f"{record['name']}: channel {branch + 1}; FIR delay {delay}")
        ax.set_xlabel("Time on sender-output timeline (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plot_spectrum(axes[1, branch], result.aligned_recovered[branch],
                      result.config.sample_rate, "Recovered")
    save_figure(fig, directory / "comparison.png")


def export_listening(output, selected):
    """ONE gain across ALL selected conditions; preserve cross-case levels."""
    groups = {}
    for name, result in selected.items():
        exports = {"transmitted": result.transmitted}
        for branch in range(2):
            exports[f"source_{branch + 1}"] = result.inputs[branch]
            exports[f"reference_{branch + 1}"] = result.sender_filtered[branch]
            exports[f"recovered_aligned_{branch + 1}"] = result.aligned_recovered[branch]
        groups[name] = exports
    gain = playback_gain([x for exports in groups.values() for x in exports.values()])
    manifest = {"shared_gain": gain, "peak_limit": 0.95, "cases": {}}
    for name, exports in groups.items():
        metadata = {}
        for filename, samples in exports.items():
            path = output / name / f"{filename}.wav"
            write_wav(path, samples * gain, int(selected[name].config.sample_rate))
            metadata[path.name] = {
                "frames": len(samples),
                "unscaled_peak": float(np.max(np.abs(samples))),
                "scaled_peak": float(np.max(np.abs(samples * gain))),
            }
        manifest["cases"][name] = metadata
    save_json(output / "listening.json", manifest)
    return manifest


def plot_sweeps(output, records, timings, selected):
    filters = [r for r in records if r["family"] == "filter"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for window in ("hamming", "rectangular"):
        rows = [r for r in filters if r["config"]["window"] == window]
        taps = [r["config"]["num_taps"] for r in rows]
        axes[0].semilogy(taps, [max(c["steady_relative_rmse"] for c in r["channels"]) for r in rows],
                         "o-", label=window)
        axes[1].plot(taps, [r["filter"]["stopband_attenuation_db"] for r in rows], "o-", label=window)
    largest = max(t["input_length"] for t in timings)
    rows = [t for t in timings if t["input_length"] == largest]
    for method in ("direct", "fft"):
        axes[2].semilogy([r["num_taps"] for r in rows],
                         [r["processing"][method]["median_seconds"] * 1000 for r in rows],
                         "o-", label=method)
    for ax, title, ylabel in zip(
        axes,
        ("Worst-channel steady reconstruction", "Worst stopband gain: cutoff + 500 Hz onward",
         f"Convolution runtime, N={largest} (Hamming)"),
        ("Relative RMSE", "Attenuation (dB)", "Median processing time (ms)"),
    ):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Number of FIR taps")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
    save_figure(fig, output / "filter_tradeoffs.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, family, field, xlabel in (
        (axes[0], "cutoff", "cutoff_hz", "Cutoff (Hz)"),
        (axes[1], "carrier", "carrier_hz", "Second carrier (Hz)"),
    ):
        rows = [r for r in records if r["family"] == family or r["name"] == "baseline"]
        value = lambda r: r["config"][field][1] if field == "carrier_hz" else r["config"][field]
        rows.sort(key=value)
        for branch in range(2):
            ax.semilogy([value(r) for r in rows],
                        [r["channels"][branch]["steady_relative_rmse"] for r in rows],
                        "o-", label=f"Channel {branch + 1}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Steady relative RMSE")
        ax.grid(True, alpha=0.3)
        ax.legend()
    save_figure(fig, output / "frequency_sweeps.png")

    fig, axes = plt.subplots(3, 1, figsize=(11, 10))
    for ax, name in zip(axes, ("baseline", "overlap", "aliasing")):
        result = selected[name]
        plot_spectrum(ax, result.transmitted, result.config.sample_rate, name)
        for carrier in result.config.carrier_hz:
            ax.axvspan(carrier - result.config.cutoff_hz, carrier + result.config.cutoff_hz, alpha=0.12)
        ax.axvline(result.config.sample_rate / 2, color="red", linestyle="--", label="Nyquist")
        ax.set_xlim(0, 9000)
        ax.set_title(f"{name}: actual sampled spectrum; shading = nominal positive bands")
        ax.legend()
    save_figure(fig, output / "frequency_plans.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, taps in zip(axes, (11, 101)):
        names = ("hamming_11", "rectangular_11") if taps == 11 else ("baseline", "rectangular_101")
        for name in names:
            result = selected[name]
            plot_filter_response(ax, result.coefficients, result.config.sample_rate, result.config.window)
        ax.set_title(f"{taps} taps")
    save_figure(fig, output / "window_responses.png")


def plot_timings(output, timings):
    fig, ax = plt.subplots(figsize=(11, 6))
    tap_counts = sorted({row["num_taps"] for row in timings})
    for color, taps in enumerate(tap_counts):
        rows = [r for r in timings if r["num_taps"] == taps]
        for method, linestyle in (("direct", "--"), ("fft", "-")):
            medians = np.array([r["processing"][method]["median_seconds"] for r in rows]) * 1000
            lower = np.array([r["processing"][method]["q25_seconds"] for r in rows]) * 1000
            upper = np.array([r["processing"][method]["q75_seconds"] for r in rows]) * 1000
            ax.errorbar([r["input_length"] for r in rows], medians,
                        yerr=[medians - lower, upper - medians],
                        fmt="o", linestyle=linestyle, color=f"C{color}",
                        label=f"{method}, M={taps}", capsize=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Input length N")
    ax.set_ylabel("Median convolution processing time (ms); bars = IQR")
    ax.set_title("Prepared coefficients / FFT plans; padding and filter FFT included")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2)
    save_figure(fig, output / "convolution_timing.png")

    largest = max(r["input_length"] for r in timings)
    rows = [r for r in timings if r["input_length"] == largest]
    fig, ax = plt.subplots(figsize=(9, 4))
    for key, label in (("filter_setup", "FIR coefficient setup"), ("fft_plan_setup", "Fresh FFT plan setup")):
        ax.plot([r["num_taps"] for r in rows],
                [r[key]["median_seconds"] * 1000 for r in rows], "o-", label=label)
    ax.set_xlabel("Filter length M")
    ax.set_ylabel("Median setup time (ms)")
    ax.set_title(f"Setup measured separately; convolution input N={largest}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save_figure(fig, output / "setup_costs.png")


def write_findings(output, records, timings):
    by_name = {r["name"]: r for r in records}
    lines = [
        "# Milestone 5 — measured findings", "",
        "Generated from this run; timing values are machine-dependent.", "",
        "## Baseline and deliberate failures", "",
        "| Case | Ch. 1 relative RMSE | Ch. 2 relative RMSE | Worst leakage/source (dB) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in ("baseline", "overlap", "aliasing"):
        row = by_name[name]
        values = [c["steady_relative_rmse"] for c in row["channels"]]
        leakage = max(item["leakage_db"] for item in row["leakage"])
        lines.append(f"| {name} | {values[0]:.6g} | {values[1]:.6g} | {leakage:.2f} |")
    lines += [
        "", "Overlap should be examined with the single-source leakage measurements. "
        "Aliasing can distort a channel through its own folded double-carrier image, "
        "even if cross-channel leakage remains small.",
        "", "## Filter and window observations", "",
        "| Window | Taps | Worst-channel relative RMSE | Stopband attenuation (dB) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in records:
        if row["family"] == "filter":
            error = max(c["steady_relative_rmse"] for c in row["channels"])
            lines.append(f"| {row['config']['window']} | {row['config']['num_taps']} | "
                         f"{error:.6g} | {row['filter']['stopband_attenuation_db']:.2f} |")
    lines += [
        "", "Stopband measurement starts 500 Hz above cutoff; passband measurement "
        "ends 400 Hz below cutoff. See JSON for grid length and passband deviation. "
        "Hamming trades a wider transition for smaller sidelobes; it need not have "
        "the smallest reconstruction error for every tap count and tone. More taps "
        "do not guarantee monotonic error at every discrete test frequency.",
        "", "This suite intentionally includes an 850 Hz tone near the 1 kHz cutoff. "
        "It is outside the diagnostic pass region (ending at 600 Hz for this cutoff). "
        "Additional receiver attenuation there can dominate reconstruction error "
        "even while the measured far-stopband attenuation is good.",
        "", "## Runtime observations", "",
        "| Input N | Filter M | Direct median (ms) | FFT median (ms) | Direct / FFT |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in timings:
        direct = row["processing"]["direct"]["median_seconds"] * 1000
        fast = row["processing"]["fft"]["median_seconds"] * 1000
        lines.append(f"| {row['input_length']} | {row['num_taps']} | {direct:.4f} | "
                     f"{fast:.4f} | {row['direct_over_fft_median_ratio']:.3f} |")
    lines += [
        "", "Ratios greater than 1 mean FFT was faster in this run. The direct "
        "implementation uses Python nested loops; FFT butterflies use NumPy array "
        "operations. This is not a universal algorithm crossover or a comparison "
        "against optimized library convolution. Each series has a warm-up, raw "
        "repetitions, median, and quartiles. Setup is measured separately; FFT "
        "processing includes padding and both forward transforms. Separate setup "
        "medians are not a measured end-to-end cold-start time.",
        "", "## Interpretation limits", "",
        "- Reference = sender-filtered signal, not the raw source. Changing cutoff changes that reference.",
        "- JSON separates aggregate aligned error, boundary error, and steady-state error.",
        "- Finite FIR filters leak outside nominal bands; the guard is not a perfect band limit.",
        "- Fixed tones and one seed are controlled examples, not exhaustive audio-quality evidence.",
        "- No listening judgement is automated. Listen to the selected WAV comparisons at low volume.",
        "- No resampling, QAM, SSB, channel noise, or carrier synchronization error is modeled.",
        "", "## Where to look", "",
        "- `cases.csv`, `benchmarks.csv`: numeric summaries for report charts.",
        "- `summary.json`: full configurations, measurements, and timing samples.",
        "- Each case directory: unscaled arrays, per-case metrics, and comparison figure.",
        "- `listening.json`: one shared export gain for all selected case WAVs.",
    ]
    (output / "findings.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/milestone5"))
    parser.add_argument("--duration", type=float, help="Seconds per numeric/listening case; default 1, quick 0.12")
    parser.add_argument("--repeats", type=int, help="Timing repetitions; default 5, quick 3")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--quick", action="store_true", help="Same 16 conditions; shorter clips and fewer timing sizes")
    args = parser.parse_args()
    duration = args.duration if args.duration is not None else (0.12 if args.quick else 1.0)
    repeats = args.repeats if args.repeats is not None else (3 if args.quick else 5)
    if not np.isfinite(duration) or round(duration * 16000) <= 400:
        parser.error("duration must leave N > 400 samples for the longest filter")
    if repeats < 1 or args.seed < 0:
        parser.error("repeats must be positive and seed must be nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records, selected = [], {}
    audio_names = {"baseline", "overlap", "aliasing", "hamming_11",
                   "rectangular_11", "rectangular_101", "hamming_201"}
    for case in build_cases():
        print(f"Analyzing {case.name} ...", flush=True)
        for warning in case.warnings:
            print(f"  Intentional failure condition: {warning}", flush=True)
        record, result = analyze_case(case, duration)
        record["seed"] = args.seed  # Tones deterministic; RNG used in benchmarks.
        records.append(record)
        save_case(args.output_dir / case.name, record, result)
        if case.name in audio_names:
            selected[case.name] = result

    timings = []
    lengths = (128, 512) if args.quick else (256, 1024, 4096)
    taps = (11, 101) if args.quick else (11, 31, 51, 101, 201)
    for length in lengths:
        for count in taps:
            print(f"Timing N={length}, M={count} ...", flush=True)
            timings.append(benchmark_convolution(length, count, args.seed + length + count, repeats))
    dft_timings = [
        benchmark_convolution(length, 11, args.seed + length + 11, repeats, include_dft=True)
        for length in (32, 128)
    ]
    listening = export_listening(args.output_dir, selected)
    plot_sweeps(args.output_dir, records, timings, selected)
    plot_timings(args.output_dir, timings)
    write_findings(args.output_dir, records, timings)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed, "duration_seconds": duration, "quick": args.quick,
        "repeats": repeats, "warmups_per_series": 1,
        "input_tones_hz": [[200, 650], [450, 850]], "input_amplitudes": [0.45, 0.25],
        "environment": {
            "python": sys.version, "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "logical_cpu_count": os.cpu_count(),
            "timer": "time.perf_counter_ns",
        },
        "timing_scope": "Prepared convolution including validation, padding, filter FFT; setup separate.",
        "cases": records, "benchmarks": timings, "small_dft_benchmarks": dft_timings,
        "listening": listening,
    }
    save_json(args.output_dir / "summary.json", manifest)
    case_rows = []
    for row in records:
        for branch, metric in enumerate(row["channels"], start=1):
            case_rows.append({
                "case": row["name"], "family": row["family"], "channel": branch,
                "num_taps": row["config"]["num_taps"], "window": row["config"]["window"],
                "cutoff_hz": row["config"]["cutoff_hz"],
                "carrier1_hz": row["config"]["carrier_hz"][0], "carrier2_hz": row["config"]["carrier_hz"][1],
                "steady_rmse": metric["steady_rmse"], "relative_rmse": metric["steady_relative_rmse"],
                "boundary_rmse": metric["boundary_rmse"], "aligned_rmse_all": metric["aligned_rmse_all"],
                "single_source_leakage_rms": next(
                    item["leakage_rms"] for item in row["leakage"] if item["measured_channel"] == branch
                ),
                "single_source_leakage_db": next(
                    item["leakage_db"] for item in row["leakage"] if item["measured_channel"] == branch
                ),
                "stopband_attenuation_db": row["filter"]["stopband_attenuation_db"],
            })
    save_csv(args.output_dir / "cases.csv", case_rows)
    timing_rows = []
    for row in timings + dft_timings:
        for method, metric in row["processing"].items():
            timing_rows.append({
                "input_length": row["input_length"], "num_taps": row["num_taps"],
                "fft_length": row["fft_length"], "method": method,
                "median_seconds": metric["median_seconds"], "q25_seconds": metric["q25_seconds"],
                "q75_seconds": metric["q75_seconds"], "repeats": metric["repeats"],
                "max_abs_error": row["max_abs_errors"][method],
                "filter_setup_median_seconds": row["filter_setup"]["median_seconds"],
                "fft_plan_setup_median_seconds": row["fft_plan_setup"]["median_seconds"],
            })
    save_csv(args.output_dir / "benchmarks.csv", timing_rows)
    print(f"Completed {len(records)} conditions; see {args.output_dir.resolve() / 'findings.md'}")
    print("Audio uses one shared gain. Start listening at low volume.")


if __name__ == "__main__":
    main()
