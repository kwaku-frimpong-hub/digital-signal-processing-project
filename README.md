# DSP Project — Milestones 1–5

Foundations, transmission, our DFT/FFT algorithms, fast convolution, WAV audio,
and the reproducible experiment suite are implemented. Final submission
packaging remains in Milestone 6.

## Setup and run

From the `project/` directory, using [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest
uv run python experiments/milestone1.py
```

Alternatively, install with `python -m pip install -e . pytest` in a virtual
environment, then run `pytest` and `python experiments/milestone1.py`.

The demo saves three figures in `results/milestone1/`:

- `time_domain.png`: input, causal output, and delay-aligned comparison.
- `spectra.png`: input and filtered amplitude spectra.
- `filters.png`: coefficients and frequency responses of both windows.

Try a shorter filter and compare the figures:

```bash
uv run python experiments/milestone1.py --num-taps 11 --output-dir results/milestone1_short
```

Odd tap counts of at least 3 are supported. There is no automatic playback,
resampling, or hidden signal normalization.

## Suggested reading order

1. `src/dsp_project/signals.py` — time indices, sinusoids, mixtures, impulses.
2. `src/dsp_project/convolution.py` — explicit nested-loop convolution.
3. `src/dsp_project/filters.py` — windowed sinc, normalization, and filtering.
4. `tests/` — small examples of the properties each function must satisfy.
5. `experiments/milestone1.py` — puts the pieces together.
6. `src/dsp_project/plotting.py` — diagnostic figures.

The existing `main.py` scaffold is not the demo entry point; use the command above.

## What the demo does

At 8000 samples/second, generate 0.25 seconds of a 200 Hz sine plus a 2000 Hz
sine. Apply a 101-tap Hamming low-pass filter with cutoff 1000 Hz.
The low tone should remain while the high tone is strongly attenuated.

The rectangular and Hamming responses illustrate the tradeoff between
transition width and sidelobe suppression. Hamming is not uniformly better at
every frequency, and short filters do not behave like ideal brick-wall filters.

### Convolution and delay

For an input of N samples and a filter of M coefficients, full convolution
returns N + M - 1 samples. Samples outside each input are treated as zero.
The trailing tail is retained rather than silently discarded.

Our symmetric odd-length FIR has delay D = (M - 1)/2 samples. For 101 taps at
8000 Hz this is 50 samples, or 6.25 ms. The filtering routine retains this delay.
Only the comparison plot extracts `output[D:D+N]` to align signals.
The error calculation then excludes D samples at each boundary to avoid
comparing startup/shutdown transients with an infinite-duration reference.

### Filter formula

For `b = 2 * cutoff_hz / sample_rate`:

```text
D = (M - 1) / 2
h[n] = b * sinc(b * (n - D)),       n = 0, ..., M-1
sinc(u) = sin(pi*u) / (pi*u),       sinc(0) = 1
```

Multiply by either a rectangular window (all ones) or the symmetric Hamming
window `0.54 - 0.46*cos(2*pi*n/(M-1))`. Divide the coefficients by their sum
to preserve constant signals in steady state (unity DC gain).

Cutoff is in Hz, strictly below Nyquist (`sample_rate/2`). It marks the filter's
transition region; frequencies immediately below it are not necessarily
unchanged. Sine generation deliberately permits above-Nyquist frequencies for
future aliasing experiments.

## Validation and library boundaries

Tests cover known samples, impulse shifts, linearity, commutativity, real and
complex convolution, integer promotion, filter symmetry, DC gain, coefficient
formula, delay, pass/stop behavior, and a two-tone filtering example.

Production convolution uses our own algorithms. NumPy's convolution and FFT
are used as independent references in tests. NumPy's FFT is also used in
diagnostic plotting helpers, but never in production filtering or transforms.
Plotting spectra are one-sided, without a taper, so finite-record leakage can
be visible.

## Milestone 2 — two-channel transmission

```bash
uv run python experiments/milestone2.py
uv run python experiments/milestone2.py --active-channels 1 --output-dir results/milestone2_single
uv run python experiments/milestone2.py --active-channels 2 --output-dir results/milestone2_second
```

Read these files in order:

1. `src/dsp_project/modulation.py` — cosine carriers and the factor 2 at reception.
2. `src/dsp_project/pipeline.py` — configuration, full chain, intermediate arrays,
   explicit delays, and reconstruction metrics.
3. `tests/test_pipeline.py` — single-channel leakage, two-channel recovery,
   independent NumPy reference, and configuration checks.
4. `experiments/milestone2.py` — plots and saved numerical results.

### Pipeline

```text
input 1 -> low-pass -> multiply by cos(2*pi*f1*n/fs) --+
                                                     +-> transmitted sum
input 2 -> low-pass -> multiply by cos(2*pi*f2*n/fs) --+

sum -> multiply by 2*cos(2*pi*f1*n/fs) -> low-pass -> recovered 1
sum -> multiply by 2*cos(2*pi*f2*n/fs) -> low-pass -> recovered 2
```

The shared medium is addition only: no noise, phase offset, or propagation
delay. Both inputs must be real, finite, nonempty, and equally long.

Default configuration: fs = 16 kHz, cutoff = 1 kHz, carriers = 2 and 5 kHz,
101 Hamming taps, and nominal guard = 250 Hz. The demo uses baseband tones of
200 and 600 Hz. Each input also includes a small 3500 Hz tone to show the
sender filter removing an out-of-band component.

Positive-frequency transmission bands are nominally 1–3 and 4–6 kHz.
The configuration checks zero/Nyquist crossings, band spacing, and folded
demodulation images at `2*f1`, `2*f2`, `f1+f2`, and `abs(f1-f2)`.
These checks use the nominal cutoff, not a claimed perfect band limit.
Finite filters have skirts; inspect their response and reconstruction errors.
The plots use a library FFT for diagnostics only, as in Milestone 1.

For later failure experiments, `--allow-unsafe-bands` permits unsafe frequency
plans with a warning. It does not bypass malformed signal/filter parameters.
All major settings can be changed; run `--help` for the list.

### Delays and comparisons

For N raw samples, M taps, and D = (M-1)/2:

| Stage | Length | Delay relative to raw input |
| --- | --- | --- |
| Sender-filtered / modulated / transmitted / mixed | N + M - 1 | D |
| Recovered | N + 2*(M-1) | 2D |

Delay here refers to the baseband envelope, not a shifted carrier clock.
Every carrier starts at the same absolute sample index zero. We do not
subtract the sender delay from the receiver's carrier phase.

The PDF asks for comparison to the **sender-filtered** inputs. Consequently,
`aligned_recovered` removes only the additional receiver delay D. It does not
alter the full recovered arrays. Receiver filtering can still add ripple and
attenuation after alignment, so perfect reconstruction is not expected.

Metrics include:

- RMSE over the complete delay-aligned sender reference (including boundaries).
- Steady-state RMSE and relative RMSE, without gain normalization.
- Explicit steady-state indices `[3D, N-D)` on the sender-output timeline.

The steady interval excludes both FIR boundary regions. It requires N > 4D;
shorter signals can still be transmitted but cannot use these steady metrics.
For an inactive channel, relative error is undefined (`null` in JSON) and
absolute RMSE measures leakage from the active channel.

### Saved results

`results/milestone2/` contains:

- `reconstruction.png`: raw signals, causal outputs, and aligned comparisons.
- `stage_spectra.png`: sender-filtered, modulated, and recovered spectra.
- `transmitted_spectrum.png`: combined spectrum with nominal bands shaded.
- `metrics.json`: complete configuration, active inputs, delays, and errors.
- `signals.npz`: coefficients and all intermediate arrays, without scaling.

For example, inspect arrays interactively with
`np.load("results/milestone2/signals.npz")`; array names are listed in `.files`.
No WAV output was included in Milestone 2. Milestone 3 adds the FFT backend below.

## Milestone 3 — Fourier transforms and fast convolution

```bash
uv run pytest
uv run python experiments/milestone3.py
uv run python experiments/milestone2.py --convolution-method fft --output-dir results/milestone2_fft
```

The existing direct backend remains the default. All full-output lengths, delay
conventions, and intermediate signals are unchanged when choosing FFT.

### Suggested reading order

1. `src/dsp_project/transforms.py`: direct DFT, inverse by conjugation, bit
   reversal, iterative butterflies, precomputed twiddles, and inverse FFT.
2. `tests/test_transforms.py`: hand-calculated spectra, seeded random
   comparisons, round trips, length checks, and a no-trigonometry execution test.
3. `src/dsp_project/convolution.py`: direct, DFT, and FFT convolution side by side.
4. `tests/test_fast_convolution.py`: zero padding, tails, real/complex signals.
5. `src/dsp_project/filters.py` and `pipeline.py`: backend selection.
6. `experiments/milestone3.py`: complete numerical-equivalence demonstration.

### Transform conventions

```text
DFT:  X[k] = sum_n x[n] * exp(-2*pi*i*k*n/N)
IDFT: x[n] = sum_k X[k] * exp(+2*pi*i*k*n/N) / N
```

DFT/IDFT accept any positive input length. They cost O(N²) operations, so use
small examples. They compute one row at a time, avoiding a large N-by-N matrix.
The iterative FFT/IFFT cost O(N*log2(N)) and support power-of-two lengths,
including length 1. They never silently pad input.
All transforms return complex arrays, leave inputs untouched, and reject empty,
nonfinite, and multidimensional input.

The FFT first reorders input in bit-reversed order, then combines groups of
width 2, 4, 8, ..., N. Each stage uses factors from a precomputed table of
N-th roots of unity. Independent butterflies are processed together with array
operations; no library FFT is called. IFFT uses
`conj(FFT(conj(X))) / N`, reusing the same plan and twiddle table.
Only the iterative FFT is implemented; a second, recursive implementation is
not needed for the chosen project scope.

### Setup versus processing

```python
from dsp_project.transforms import FFTPlan

plan = FFTPlan(8)             # Setup: bit-reversal indices and sin/cos table.
spectrum = plan.fft([1, 2, 3, 4, 0, 0, 0, 0])  # No trig in execution.
restored = plan.ifft(spectrum)
```

`get_fft_plan(N)` caches up to 16 plans. Convenience functions `fft(x)` and
`ifft(X)` prepare a plan on first use at a new length; repeated calls reuse it.
For setup-free measurements, explicitly prepare and retain an `FFTPlan` before
timing execution. Pipeline FFT setup prepares both required convolution lengths
before processing the sender and receiver branches.

### Linear convolution through transforms

For lengths N and M, the required full result has L = N + M - 1 samples:

1. Zero-pad both sequences to at least L.
2. Transform both.
3. Multiply spectra elementwise.
4. Apply the inverse transform.
5. Keep the first L samples.

`convolve_dft()` uses exactly L transform samples and is intended for small
checks. `convolve_fft()` pads to `next_power_of_two(L)`. Without sufficient
padding, the tail would wrap into the beginning (circular convolution).
Real inputs produce real output by discarding only the inverse transform's
roundoff imaginary residue. Complex inputs retain their complex output.
Neither backend rounds, normalizes gains, nor discards the linear-convolution
tail. `apply_fir(..., method="direct" | "dft" | "fft")` exposes all three;
the transmission configuration deliberately offers only `"direct"` and `"fft"`.

### Validation and outputs

Tests compare our transforms with NumPy, compare FFT against DFT for many
seeded random real/complex signals, verify inverse transforms, and check
convolution and full pipeline stages against direct/reference implementations.
A prepared-plan test makes sine/cosine/exponential and library FFT calls fail,
ensuring FFT/IFFT execution does not depend on them.

`results/milestone3/` contains:

- `comparison.json`: seed, configurations, transform/convolution differences,
  all pipeline-stage differences, and reconstruction metrics for both backends.
- `transforms.png`: two-tone spectra and FFT-versus-DFT numerical difference.
- `pipeline_difference.png`: complete recovered FFT outputs minus direct outputs.

Expect numerical differences near floating-point precision, not exactly zero.
Agreement between backends does not eliminate finite-filter distortion: both
implement the same FIR and therefore have the same reconstruction limitations.
These are correctness checks, not formal performance benchmarks. Repeated
timings, setup-cost reporting, and parameter sweeps remain in Milestone 5.

## Milestone 4 — audio transmission and listening

Run the complete demo without downloading audio:

```bash
uv run python experiments/milestone4.py
```

This generates two different three-second note sequences at 16 kHz, filters
them, transmits them together, and reconstructs both using our FFT convolution.
The notes contain higher harmonics so sender filtering is audible too.
Synthetic clips are test material, not speech/music recordings.

To transmit your own short clips:

```bash
uv run python experiments/milestone4.py \
  --input1 assets/first.wav --input2 assets/second.wav \
  --output-dir results/my_audio
```

Supply both files or neither. Both WAV files must have the **same sample
rate**; the file rate is used automatically, not overwritten with a default.
`--sample-rate` selects the rate for synthetic clips or asserts the expected
rate of WAV inputs. It never resamples or relabels WAV samples.
The default 1 kHz cutoff and 2/5 kHz carriers require sufficient sampling
headroom; low-rate audio may require different cutoff/carrier settings.
Unsafe frequency plans are rejected.

### Input policies

- Read uncompressed integer PCM WAV: 8, 16, 24, or 32 bits; mono or stereo.
- Float WAV, compressed WAV, and more than two channels are unsupported.
- Default stereo conversion: channel arithmetic mean. Opposite-phase stereo
  can cancel; `--stereo first` takes only the first (left) channel instead.
- Default `--length-policy pad`: append silence to the shorter clip.
- `--length-policy trim`: retain only the common duration.
- `--length-policy strict`: reject unequal durations.
- The core numerical pipeline still requires equally long arrays; preparation
  is explicitly performed by the audio workflow.

Example:

```bash
uv run python experiments/milestone4.py \
  --input1 assets/first.wav --input2 assets/second.wav \
  --stereo first --length-policy trim --num-taps 201 \
  --output-dir results/audio_trimmed
```

`--duration` applies only to synthetic generation, not WAV trimming.
Use short recordings initially: this implementation retains all intermediate
signals and uses whole-signal FFT convolution, not streaming/block processing.

### Listening outputs and gain

The output directory contains nine mono PCM16 WAV files:

- `source_1.wav`, `source_2.wav`: prepared mono inputs, after pad/trim.
- `sender_filtered_1.wav`, `sender_filtered_2.wav`: comparison references.
- `transmitted.wav`: combined modulated signal.
- `recovered_1.wav`, `recovered_2.wav`: full causal outputs, including tails.
- `recovered_aligned_1.wav`, `recovered_aligned_2.wav`: remove only the receiver
  delay, giving the same timeline and length as the sender-filtered references.

**Start playback at low volume**, particularly for the transmitted signal.
Listen to `sender_filtered_1.wav` versus `recovered_aligned_1.wav`, then repeat
for channel 2. Compare raw sources with sender-filtered audio separately to hear
bandwidth reduction; that is not receiver reconstruction error.
Nothing automatically plays sound.

All listening files receive **one shared, attenuation-only gain** that keeps
their peaks at or below `--playback-peak` (default 0.95). There is no independent
per-file normalization. This preserves amplitude relationships across files
and avoids silently clipping a potentially larger summed waveform.
The low-level WAV writer rejects samples outside [-1, 1]; exporting exact +1
uses the largest PCM16 value. PCM16 quantization introduces at most one step
(1/32768) of sample error.

Numerical computation and error metrics use the original unscaled arrays,
never exported or re-imported WAV data. The common gain affects listening
copies only.

Other outputs:

- `metrics.json`: file metadata, preparation policies, configuration, delays,
  shared playback gain, per-export peaks, and unscaled reconstruction errors.
- `signals.npz`: unscaled prepared inputs and all intermediate DSP arrays.
- `audio_comparison.png`: reference/recovered time traces and spectra.

Without changing the output directory, rerunning replaces generated results.
The demo refuses to overwrite an input file with an output artifact.
Use separate output directories for comparisons you want to retain.

### Reading and validation

1. `src/dsp_project/audio.py`: PCM conversion, stereo policies, length matching,
   sample-rate checks, export, and shared playback gain.
2. `experiments/milestone4.py`: audio preparation, unchanged DSP pipeline, WAV
   exports, unscaled metrics, and plots.
3. `tests/test_audio.py`: integer formats, PCM16 round trip, stereo cancellation,
   length/rate checks, malformed files, clipping rejection, and export gain.
4. `tests/test_audio_demo.py`: actual CLI runs with synthetic and WAV inputs,
   output validation, unchanged metrics, and input-file overwrite protection.

No sample-rate converter or external audio dependency has been added.

## Milestone 5 — reproducible experiments

Run the full suite from `project/`:

```bash
uv run python experiments/milestone5.py
```

For a faster smoke run (all conditions, shorter audio and fewer timing sizes):

```bash
uv run python experiments/milestone5.py --quick --output-dir results/milestone5_quick
```

Customize duration, repetitions, or benchmark input seed:

```bash
uv run python experiments/milestone5.py --duration 2 --repeats 7 --seed 2026 \
  --output-dir results/milestone5_repeat
```

Do not run other CPU-heavy work concurrently with measurements. These are
practical wall-clock benchmarks, not isolated laboratory measurements.
The numerical/audio cases are deterministic; timings and system metadata
are expected to vary between runs. Reusing an output directory overwrites
generated files; use a new directory when retaining comparisons.

### Controlled conditions

All 16 conditions use 16 kHz, the FFT backend, and the same two-tone inputs:
channel 1 = 200/650 Hz, channel 2 = 450/850 Hz, amplitudes 0.45/0.25.
Default duration is one second. A single setting changes relative to the
101-tap Hamming baseline, except for the explicitly labeled window/tap grid.

| Study | Conditions |
| --- | --- |
| Filter/window grid | 11, 31, 51, 101, 201 taps × Hamming/rectangular |
| Cutoff | 600, 1000 (baseline), 1300 Hz |
| Carrier spacing | Second carrier 4500, 5000 (baseline), 6000 Hz; first fixed at 2000 Hz |
| Deliberate overlap | Carriers 2000 and 2900 Hz |
| Deliberate aliasing | Carriers 2000 and 7800 Hz; upper band exceeds 8 kHz Nyquist |

Baseline rows are reused across studies instead of unnecessarily repeated.
The two failure cases explicitly enable unsafe bands and capture configuration
warnings in their records and console output. They are experiments, not
recommended operating settings.

The 850 Hz tone is intentionally near the 1 kHz cutoff, illustrating how
receiver transition-band attenuation can cause error even without band overlap.
Changing cutoff changes the sender-filtered reference too; low reconstruction
error alone does not mean all raw-input frequencies survived.

### Measurements

Each condition saves:

- Full configuration, expected failure (if any), captured warnings, nominal
  positive-frequency bands, duration, seed, and causal delays.
- Per-channel aggregate aligned RMSE, steady-state RMSE/relative RMSE, and
  **boundary-only RMSE**, with sample counts and steady interval indices.
- Two additional runs, one active source at a time, to measure leakage into
  the inactive receiver. Leakage ratio = inactive receiver RMS / active
  sender-filtered reference RMS; leakage dB = 20*log10(ratio).
- FIR maximum pass-region gain deviation and worst stop-region attenuation,
  computed using our FFT on at least 4096 points.

The pass diagnostic ends 400 Hz below cutoff; the stop diagnostic starts
500 Hz above cutoff. These fixed margins deliberately exclude the transition
region. A short Hamming filter can still have a wide transition extending into
the chosen stop region; report the measured result rather than assuming it
must beat rectangular truncation everywhere.
Gain and error quantities are measured without audio scaling or quantization.
Reported dB values use a 1e-15 floor for logarithms (a numerical convention,
not a claim of infinite measurement precision).

### Timing methodology

The full timing grid uses input lengths 256, 1024, 4096 and FIR lengths
11, 31, 51, 101, 201. Each pair compares direct versus FFT convolution on the
**same seeded input and same Hamming coefficients**. Two extra small cases
(N = 32/128, M = 11) also time DFT convolution. DFT timing is limited to output
lengths at most 512 to avoid impractical quadratic work.

For every timing series:

1. One warm-up, followed by five repetitions by default.
2. Save raw durations, median, 25th percentile, and 75th percentile.
3. Check numerical agreement before timing; save maximum sample difference.
4. Time FIR coefficient construction separately.
5. Time fresh FFT-plan construction separately, bypassing the plan cache.
6. Prepopulate the plan cache before convolution processing measurements.

Processing times include validation, allocation/padding, **both** forward
transforms (including the filter transform), spectral multiplication, inverse
transform, and cropping. Filter coefficients and FFT twiddle preparation are
excluded. There is no pretransformed filter cache or block processing.
Setup is reported separately, not silently included or added to a purported
cold-start measurement.

This compares our implementations: direct convolution has Python scalar loops,
while FFT butterflies use NumPy array operations. A large measured speed ratio
is **not** a universal FFT advantage or an optimized-library crossover estimate.
The suite records Python/NumPy/Matplotlib versions, OS, architecture, processor
description where available, logical CPU count, and timer choice.
Quick mode retains all 16 numerical conditions but uses 0.12-second audio,
three repetitions, N = 128/512 and M = 11/101, unless overridden.

### Output guide

Start with `results/milestone5/findings.md`, generated from the actual run.
It contains measured tables and interpretation cautions, not invented results.

| Output | Purpose |
| --- | --- |
| `summary.json` | All conditions, environment, seed, raw timing repetitions, and metrics |
| `cases.csv` | Per-channel reconstruction, boundary, leakage, and filter results |
| `benchmarks.csv` | Convolution timings, numerical errors, and setup medians |
| `filter_tradeoffs.png` | Tap count versus error, stop attenuation, and processing time |
| `frequency_sweeps.png` | Cutoff/carrier changes versus reconstruction error |
| `frequency_plans.png` | Baseline/overlap/alias sampled spectra with nominal bands |
| `window_responses.png` | Hamming versus rectangular frequency responses |
| `convolution_timing.png` | Direct/FFT median timings with interquartile error bars |
| `setup_costs.png` | FIR coefficient and FFT-plan setup times |
| `<case>/metrics.json` | Complete per-case record |
| `<case>/signals.npz` | Unscaled inputs and all intermediate signals |
| `<case>/comparison.png` | Interior waveform comparison and recovered spectra |

Selected cases also contain listening WAVs: baseline, overlap, aliasing,
Hamming 11/201, and rectangular 11/101. Compare `reference_1.wav` against
`recovered_aligned_1.wav`, then repeat for channel 2.
Source and transmitted WAVs are included as well. **Start at low volume.**
`listening.json` records **one shared gain across every selected case and file**,
preserving levels across conditions, with a 0.95 peak limit.

Audio consists of controlled test tones, not an automated perceptual-quality
assessment or a substitute for listening to your own recordings in Milestone 4.
Severe aliasing can increase self-distortion without much cross-channel leakage;
look at both error and leakage metrics.

### Reading order and tests

1. `src/dsp_project/experiments.py`: case definitions, measurements, and timing.
2. `experiments/milestone5.py`: artifact generation, charts, audio, and findings.
3. `tests/test_experiments.py`: controlled design, deterministic metrics,
   deliberate failure effects, boundary partition, and timer statistics.
4. `tests/test_experiment_demo.py`: quick CLI workflow and artifact validation.

Run `uv run pytest` to include the smoke suite. Timing tests check structure and
correctness, not a fragile requirement that one algorithm must always be faster.
