"""Transmit two WAV clips or a reproducible synthetic listening demonstration."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dsp_project.audio import playback_gain, prepare_audio_pair, read_wav, write_wav
from dsp_project.pipeline import TransmissionConfig, reconstruction_metrics, transmit
from dsp_project.plotting import plot_spectrum, plot_time
from dsp_project.signals import time_axis


def synthetic_clips(sample_rate: int, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """Two distinct short note sequences with quiet high-frequency harmonics."""
    times = time_axis(sample_rate, duration)
    first = np.zeros_like(times)
    second = np.zeros_like(times)
    # Eight notes, each with a smooth attack/release to reduce click artifacts.
    for indices, f1, f2 in zip(
        np.array_split(np.arange(len(times)), 8),
        (220, 277, 330, 440, 330, 277, 247, 220),
        (659, 587, 523, 494, 523, 587, 659, 784),
    ):
        t = times[indices]
        envelope = np.sin(np.linspace(0, np.pi, len(indices))) ** 2
        first[indices] = envelope * (0.5 * np.sin(2 * np.pi * f1 * t)
                                    + 0.12 * np.sin(2 * np.pi * 6 * f1 * t))
        second[indices] = envelope * (0.5 * np.sin(2 * np.pi * f2 * t)
                                     + 0.12 * np.sin(2 * np.pi * 3 * f2 * t))
    return first, second


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input1", type=Path)
    parser.add_argument("--input2", type=Path)
    parser.add_argument("--stereo", choices=("mean", "first"), default="mean")
    parser.add_argument("--length-policy", choices=("pad", "trim", "strict"), default="pad")
    parser.add_argument("--sample-rate", type=int, help="Synthetic rate or required WAV rate")
    parser.add_argument("--duration", type=float, default=3, help="Synthetic clip duration only")
    parser.add_argument("--cutoff-hz", type=float, default=1000)
    parser.add_argument("--carriers", type=float, nargs=2, default=(2000, 5000))
    parser.add_argument("--num-taps", type=int, default=101)
    parser.add_argument("--window", choices=("hamming", "rectangular"), default="hamming")
    parser.add_argument("--convolution-method", choices=("direct", "fft"), default="fft")
    parser.add_argument("--playback-peak", type=float, default=0.95)
    parser.add_argument("--output-dir", type=Path, default=Path("results/milestone4"))
    args = parser.parse_args()
    if (args.input1 is None) != (args.input2 is None):
        parser.error("provide both --input1 and --input2, or neither for synthetic clips")

    try:
        if args.input1 is not None:
            first = read_wav(args.input1, args.stereo)
            second = read_wav(args.input2, args.stereo)
            signals = prepare_audio_pair(first, second, args.length_policy)
            sample_rate = first.sample_rate
            if args.sample_rate is not None and args.sample_rate != sample_rate:
                raise ValueError("--sample-rate cannot relabel WAV audio; resampling is not implemented")
            source_metadata = [
                {"path": str(path.resolve()), "frames": len(audio.samples),
                 "sample_rate": audio.sample_rate, "channels": audio.source_channels,
                 "sample_width_bytes": audio.sample_width_bytes}
                for path, audio in ((args.input1, first), (args.input2, second))
            ]
        else:
            sample_rate = args.sample_rate if args.sample_rate is not None else 16000
            signals = synthetic_clips(sample_rate, args.duration)
            source_metadata = [{"kind": "synthetic note sequence", "duration": args.duration}]
        config = TransmissionConfig(
            sample_rate=sample_rate, cutoff_hz=args.cutoff_hz,
            carrier_hz=tuple(args.carriers), num_taps=args.num_taps,
            window=args.window, convolution_method=args.convolution_method,
        )
        result = transmit(*signals, config)
        metrics = reconstruction_metrics(result)

        # Retain causal full outputs and make extra, explicitly aligned files
        # for direct A/B listening against sender-filtered references.
        exports = {"transmitted": result.transmitted}
        arrays = {"coefficients": result.coefficients, "transmitted": result.transmitted}
        for branch in range(2):
            number = branch + 1
            exports[f"source_{number}"] = result.inputs[branch]
            exports[f"sender_filtered_{number}"] = result.sender_filtered[branch]
            exports[f"recovered_{number}"] = result.recovered[branch]
            exports[f"recovered_aligned_{number}"] = result.aligned_recovered[branch]
            for name in ("inputs", "sender_filtered", "modulated", "demodulated", "recovered"):
                arrays[f"{name}_{number}"] = getattr(result, name)[branch]
        gain = playback_gain(list(exports.values()), args.playback_peak)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    # Refuse to overwrite source files when an input is inside the output folder.
    if args.input1 is not None:
        inputs = {args.input1.resolve(), args.input2.resolve()}
        filenames = [f"{name}.wav" for name in exports] + [
            "signals.npz", "metrics.json", "audio_comparison.png",
        ]
        outputs = {(args.output_dir / name).resolve() for name in filenames}
        if inputs & outputs:
            parser.error("an output WAV would overwrite an input; choose another --output-dir")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_metadata = {}
    for name, samples in exports.items():
        write_wav(args.output_dir / f"{name}.wav", samples * gain, sample_rate)
        export_metadata[f"{name}.wav"] = {
            "frames": len(samples),
            "unscaled_peak": float(np.max(np.abs(samples))),
            "exported_peak": float(np.max(np.abs(samples * gain))),
        }
    np.savez(args.output_dir / "signals.npz", **arrays)
    report = {
        "config": asdict(config), "sources": source_metadata,
        "stereo_policy": args.stereo, "length_policy": args.length_policy,
        "prepared_input_frames": len(signals[0]),
        "receiver_delay_samples": result.receiver_delay,
        "total_delay_samples": result.total_delay,
        "playback_gain": gain, "playback_peak_limit": args.playback_peak,
        "export_format": "mono PCM16; one shared export-only gain",
        "metrics_use_unscaled_samples": True, "channels": metrics,
        "exports": export_metadata,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for branch in range(2):
        plot_time(axes[0, branch], result.sender_filtered[branch], sample_rate, "Sender-filtered reference")
        plot_time(axes[0, branch], result.aligned_recovered[branch], sample_rate, "Aligned recovered")
        plot_spectrum(axes[1, branch], result.sender_filtered[branch], sample_rate, "Sender-filtered")
        plot_spectrum(axes[1, branch], result.aligned_recovered[branch], sample_rate, "Recovered")
        axes[0, branch].set_title(f"Channel {branch + 1} (unscaled samples)")
    fig.tight_layout()
    fig.savefig(args.output_dir / "audio_comparison.png")
    plt.close(fig)
    print(f"Audio rate: {sample_rate} Hz; frames per prepared input: {len(signals[0])}")
    print(f"Backend: {config.convolution_method}; shared export-only gain: {gain:.6g}")
    for branch, metric in enumerate(metrics, start=1):
        print(f"Channel {branch}: steady RMSE={metric['steady_rmse']:.6g}")
    print(f"WAVs, plots, unscaled arrays, and metrics saved to {args.output_dir.resolve()}")
    print("Listen at low volume; compare sender_filtered_N.wav with recovered_aligned_N.wav.")


if __name__ == "__main__":
    main()
