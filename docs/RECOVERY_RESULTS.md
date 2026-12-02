# Recovery benchmark and filtering study

The follow-up [contact-reference and withholding study](REFERENCE_VALIDITY.md)
implements an independent automatic beat audit and protected estimation API.
Its results supplement the original experiment below.

December 1, 2026. Implemented on `codex/rppg-recovery`, branched from
`de32990`; no merge or live-default change. The experiment improves estimate
availability on public videos, but it does not establish a working accuracy fix
for the user's camera. Neither primary candidate passes the frozen gates.

## What the source review changed

[rPPG-Toolbox postprocessing](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/evaluation/post_process.py)
integrates derivative predictions, removes a smoothness-prior trend, and uses a
first-order Butterworth bandpass. PulseTrace already uses linear detrending and
a fourth-order zero-phase Butterworth filter. Those differences are reasonable
experimental factors, not evidence that one implementation has a universal
filtering bug. We isolated detrending and order while preserving the existing
40–200 BPM band, timestamps, support, edge trim, Welch calculation, and rejection
rules. Narrowing the band around a person's expected resting rate was excluded.

The [filter-selection study](https://pubmed.ncbi.nlm.nih.gov/36596253/) examines
100 filter/order combinations on more than 300 signals without motion-induced
noise. Its SNR result does not establish the best filter for moving webcam
subjects. [pyVHR's pipeline paper](https://doi.org/10.7717/peerj-cs.929) likewise
treats extraction, filtering, spectral estimation, and evaluation as distinct
stages. These sources support controlled comparisons, not copying a preferred
filter and assuming accuracy.

The [EfficientPhys implementation](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/neural_methods/model/EfficientPhys.py)
and [test configuration](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/configs/infer_configs/PURE_UBFC-rPPG_EFFICIENTPHYS.yaml)
use 72×72 RGB, frame depth 10, and derivative-normalized labels. The adapter
integrates predictions before the shared heart-rate calculation. It uses the
upstream PURE-labelled checkpoint for UBFC testing, not a checkpoint labelled
as trained on UBFC. This records upstream training provenance; training was not
independently reproduced.

## Implementation and fidelity

- Optional `neural` dependency; importing or running the classical estimator
  does not require PyTorch. Downloaded code, weights, and license notices stay
  under ignored `models/recovery`, separate from PulseTrace's MIT source.
- Static first-frame Haar face crop, enlarged by 1.5, follows the pinned
  upstream loader's integer cropping and resize operations. Ambiguous or absent
  initial faces fail explicitly rather than choosing the largest/full frame.
- Native loader parity passed exactly for cropping, float64 normalization to
  float32 input, and padded model inference on 20 public frames. The native lane
  standardizes the whole video before trimming to 180-frame chunks, then predicts
  batches of four chunks with one terminal frame appended to each batch.
- The window-only lane standardizes each completed selected window. It consumes
  no future video statistics. The original quality policy still requires its
  documented 0.5-second lookahead; this is completed-window replay, not an
  instantaneous causal filter or live acquisition benchmark.
- Larger-skin POS uses the facial convex hull with eroded edges and eye/mouth
  exclusions. Learned input retains the full enlarged face crop. These are
  distinct extraction choices, not an isolated neural-versus-classical effect.

Asset hashes, input contracts, filter profiles and cohorts were committed in
`605d895` before candidate predictions were inspected. The
[runtime registry](../examples/extraction-experiments/recovery-runtime.json)
pins upstream commit `b7500b848f84ad7f86e277b4612563b69f4f88f9` and checkpoint
SHA256 `e65a962e07bcac32a668e6acb9f8ed43cdb1b01cfb97262654dc5b55c0cf3a49`.
The [gate specification](../examples/extraction-experiments/recovery-gates.json)
was frozen in the preceding development commit. Existing baseline arithmetic
and all 34 archived face-window events replay identically.

## Filter-only replay on private saved averages

Same original 12 patches, POS/green sources, motion exclusions, selected support,
and consensus. Counts below are raw cross-region spectral votes, not validated
heart-rate readings or the final camera display policy.

| Filter profile | POS votes / 34 windows | Green votes / 34 windows | Latest session POS / 8 |
|---|---:|---:|---:|
| Original linear detrend, order 4 | 6 | 10 | 1 |
| Linear detrend, order 1 | 4 | 16 | 1 |
| Linear + smoothness prior λ100, order 4 | 7 | 10 | 1 |
| Linear + smoothness prior λ100, order 1 | 4 | 15 | 1 |

Filtering changes some votes but does not resolve the latest session's lack of
POS estimates. There is no synchronized independent per-window reference for
these sessions, so additional green votes cannot be called accuracy gains.
Private reports and archives remain local and uncommitted.

## Public regression results

All five planned recordings completed: UBFC subjects 20, 22, 23, 24, 25; 9,463
decoded frames, 49 nominal windows, 36 reference-valid nominal windows. No
recording was substituted. The original 12-second/6-second-step continuous
support and regional eligibility were retained. All primary candidates use
identical nearest-frame sampling at 30 Hz, trimmed to a common prefix divisible
by 10, with at least ten seconds and no input gap over 0.25 seconds.

Reference-validity checks preserve the existing 40–200 BPM device-label band,
2.5-second label gap limit, and assumed shared elapsed origin with offset zero.
Errors use the median label on actual waveform support; a reference-invalid
nominal window is never made scorable by shortening its support. Coverage counts
all reference-valid nominal windows, including quality and spectral abstentions.

| Matched source | Filter | Scorable / 36 | Coverage | MAE vs device BPM | Largest difference |
|---|---|---:|---:|---:|---:|
| Larger-skin POS | Original | 34 | 94.4% | 3.838 | 14.920 |
| Larger-skin POS | Order 1 | 35 | 97.2% | 3.745 | 14.846 |
| Larger-skin POS | Prior 100 | 34 | 94.4% | 3.837 | 14.924 |
| Larger-skin POS | Prior 100 + order 1 | 35 | 97.2% | 3.744 | 14.851 |
| Window-only EfficientPhys | Original | 35 | 97.2% | 3.737 | 15.462 |
| Window-only EfficientPhys | Order 1 | 35 | 97.2% | 3.735 | 15.412 |
| Window-only EfficientPhys | Prior 100 | 35 | 97.2% | 3.737 | 15.465 |
| Window-only EfficientPhys | Prior 100 + order 1 | 35 | 97.2% | 3.735 | 15.415 |

On 34 common scorable windows with the original filter, larger-skin POS and
window-only EfficientPhys MAEs are 3.838 and 3.837 BPM. On 35 common windows with
order 1, they are 3.745 and 3.735 BPM. The small differences do not establish a
preferred estimator, especially with overlapping windows and five development
recordings.

The separate native-normalization lane yields 34/36 scorable windows, 3.824 BPM
MAE and 14.947 BPM maximum difference with the original filter. Order 1 yields
35/36, 3.728 and 14.887 BPM. These retain common PulseTrace filtering/scoring;
they are not a reproduction of the Toolbox paper's full evaluation metrics.
Whole-video normalization is not a camera-compatible improvement.

For context, the preserved three-parent and twelve-patch lanes yield 31/36 and
28/36 scorable windows, 4.059 and 3.958 BPM MAE, and 15.018 and 15.156 BPM maximum
differences. They use their original support, so they are separate extraction
diagnostics rather than the matched-input filter comparison above.

The frozen target requires ≥80% coverage overall and per recording, MAE ≤5 BPM,
and no accepted difference over 10 BPM. Every primary variant fails the maximum
difference requirement. Subject 24 also has about 7.1 BPM MAE. No candidate was
selected. Fresh subjects 26, 27, 30, 31, 32 remain unevaluated.

## Negative controls and validity

Fixtures repeat one real face crop without a physiological pulse; they are
synthetic controls, separate from natural-video results. A channel-dependent
1.25 Hz lighting modulation is applied for the periodic-light fixture.

| Fixture | Larger-skin POS, all filters | Raw EfficientPhys, all filters |
|---|---|---|
| Static identical frames | Unavailable | False candidate around 180 BPM |
| Lighting-only modulation | False candidate around 75 BPM | False candidate around 75 BPM |
| No face | Original quality gate blocks inference | Original quality gate blocks inference |

These failures block promotion independently of device-label scores. A bandpass
retains artifacts inside its passband. Changing its order cannot identify whether
a periodic color change came from blood flow. The neural model is also not a
pulse-validity detector. The no-face result exercises the application gate, not
an assertion that a neural network inherently recognizes missing faces. It runs
360 blank frames through the real tracker, sampler, continuous-support selection,
and the same pre-inference support check used by the benchmark.

## Exploratory reference audit

After inspecting regression failures, a separate audit used the provided contact
PPG waveform, original reference timestamps, matching selected support, baseline
filtering/Welch and zero offset. No lag, peak, or band was fitted to predictions.
This audit is explicitly exploratory and leaves the frozen device-label results
and promotion decision unchanged.

For subject 24's 6–18 second window, the device label median is 91 BPM, the
contact-waveform spectral rate is about 109.0, larger-skin POS is about 105.9,
and window-only EfficientPhys is about 106.5. Across the 30 windows with valid
nominal device labels, usable contact-waveform support, and both baseline
candidates, MAE against the waveform rate is about 1.31 BPM for POS and 1.30 BPM
for EfficientPhys. Six of the 36 reference-valid nominal windows cannot be
included in that audit because of reference/input support limitations.

This suggests that some large device-label differences may involve reference
averaging or timing rather than an estimator failure. It does not establish a
particular sensor delay, independently verify synchronization, or justify
discarding difficult labels. The [official dataset description](https://sites.google.com/view/ybenezeth/ubfcrppg)
provides both contact waveform and reported heart rates;
[the Toolbox UBFC loader](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/dataset/data_loader/UBFCrPPGLoader.py)
uses the waveform as its label source. A future primary reference policy must be
specified before its holdout evaluation. Mirror identity, clock alignment, and
contact-waveform quality remain practical limits.

## Reproduce without opening a camera

Run from the repository root. Python 3.12 is recommended. Create a separate
environment so the classical environment remains independent of PyTorch:

```bash
python3.12 -m venv outputs/neural-runtime
outputs/neural-runtime/bin/python -m pip install -e '.[dev,neural]'
outputs/neural-runtime/bin/python scripts/download_recovery_assets.py --regression-data outputs/recovery-data
```

The asset command verifies existing downloads and fetches missing files; the
five public videos total about 9 GB. It never downloads the fresh cohort. If
needed, obtain the ordinary Face Landmarker asset using the model setup in the
main README. Upstream code and model notices remain beside the local assets.

```bash
outputs/neural-runtime/bin/python scripts/verify_recovery_backend.py \
  --video outputs/recovery-data/subject20/vid.avi \
  --output outputs/recovery-benchmark/parity.json
outputs/neural-runtime/bin/python scripts/benchmark_recovery.py
outputs/neural-runtime/bin/python scripts/audit_recovery_reference.py
```

Read `outputs/recovery-benchmark/summary.json`: all per-recording windows,
abstentions, coverage, common-window errors, largest accepted differences,
controls, source hashes, and selection outcome are included. Extraction caches
are validated against video/reference/model/source hashes. References and
predictions remain separate from input preparation. The reference audit is
written separately. Re-running uses the same frozen cohort and does not open
the camera or change streaming settings.

For existing private averages, the filter-only replay is:

```bash
python scripts/compare_filters.py \
  --samples outputs/webcam-test-4/samples.jsonl \
  --samples outputs/webcam-test-5/samples.jsonl \
  --samples outputs/webcam-lighting-1/samples.jsonl \
  --samples outputs/webcam-tracking-1/samples.jsonl \
  --output outputs/filter-comparison
```

Validation uses `python -m pytest -q`, the explicit parity check above, and a
package build. The portrait-backed MediaPipe test remains optional; the public
benchmark itself exercised the real tracker. Tested here with Python 3.12,
PyTorch 2.15.0 on CPU and Apple M4 face tracking. Inference wall times are recorded
as offline observations, not a live throughput/sample-loss benchmark.

The complete benchmark was repeated with identical values for all 49 window
records and controls. Package source and wheel builds passed. Raw videos,
downloaded assets, environments, caches, and generated reports remain ignored.
Implementation commit: `4b2e473`. Final local suite: **389 passed, 1 optional
portrait-backed test skipped**. The independent public-video benchmark and
360-frame blank-input control exercised the actual MediaPipe tracker.

## Next engineering decision

Filtering alone is not supported as the fix. First specify and validate the
contact-reference scoring policy without changing these historical results.
Then evaluate a validity policy that rejects static input and tests illumination
artifacts, with synchronized independent references. Keep larger-skin POS as a
serious comparator: the model has not demonstrated a clear advantage here.
Only a candidate that passes the numerical and control gates should consume
the fresh cohort and move into the camera worker.
