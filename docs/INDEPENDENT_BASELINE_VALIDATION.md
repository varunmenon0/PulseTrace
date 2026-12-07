# Independent same-frame baseline check

December 6, 2026, on `codex/rppg-recovery`. This offline validation leaves the
live estimator, capture settings, filters and acceptance policy unchanged. Nothing
is merged. The [protocol](../examples/extraction-experiments/independent-baseline-protocol.json)
was committed as `3e4b9fb` before predictions were evaluated.

## Question and controls

The question is whether current larger-face POS failures are explained by a
source-arithmetic mismatch with an independent published implementation. The
control is the complete checksum-pinned UBFC subject-20 recording and its paired
contact waveform. This is previously evaluated development data, not a new
holdout. None of the reserved fresh recordings was downloaded or evaluated.

All 2,016 frames were decoded and tracked once. The three lanes use identical
selected frame indices, timestamps, original parent motion exclusions, linear
detrending, fourth-order 40–200 BPM filtering, edge trim, spectral estimator,
concentration cutoff and POS/green disagreement flag:

1. Current larger-face RGB and current POS.
2. Identical larger-face RGB, independently executed pinned Toolbox POS source.
3. A separately reported ROI ablation: static first-frame Haar crop, 1.5× enlarged
   and area-resized to 72×72, followed by the independent POS source. These image
   settings follow the pinned UBFC unsupervised configuration.

The original [upstream POS function](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/unsupervised_methods/methods/POS_WANG.py)
executes in an isolated namespace; its raw source is observed before its native
downstream processing. Only that source enters the shared-filter comparison.
`np.mat` compatibility and the cascade file's relocated path are explicit. This
is not a reproduction of the entire native Toolbox package or its published
accuracy metrics. Shared filtering and validity assumptions remain possible
contributors to the webcam failures.

## Fidelity and reference

Upstream file identities are verified before executing named mathematical
functions. Nine separate finite synthetic fidelity cases passed. On natural
video, 54 independent source calls differed from the existing reference adapter
by at most **1.73×10⁻¹⁵**. The first 20 real-frame crops matched the actual pinned
loader methods **pixel for pixel**. All 28 current streaming windows passed
same-sample batch verification. One unfinished EOF window was not fabricated.

Contact eligibility is computed before camera predictions using the existing
frozen contact-only automatic beat detector. Nominal eligibility is preserved;
differences are scored on the actual selected support. No expected BPM, fitted
lag or camera-driven choice of reference enters the calculation.

Video and reference contain 2,016 samples each, but corresponding timestamps
differ by up to **0.283 seconds**. The assumed shared elapsed origin stays at
offset zero. Dataset-provided pairing and mirror checksums do not independently
verify hardware synchronization or identity against the official distribution.
The contact beats are automatic, not human-reviewed annotations.

## Public-video results

There are 28 overlapping finalized windows and 25 nominal contact-valid windows.
These are not independent trials.

| Shared-filter lane | Scored / 25 | Mean absolute difference from contact beats | Largest difference |
|---|---:|---:|---:|
| Current large-face POS | 24 | 1.741 BPM | 6.150 BPM |
| Independent POS, same face RGB | 24 | 1.742 BPM | 6.155 BPM |
| Independent POS, fixed crop | 9 | 1.918 BPM | 7.174 BPM |

The first two methods return the same 25 estimates across all 28 windows, with
two disagreement flags and one unavailable window. Their largest difference
on common returned windows is 0.0067 BPM. One returned window lacks an eligible
contact reference and is not scored.

On the nine windows scored by all lanes, the respective mean absolute
differences are 1.597, 1.598 and 1.918 BPM. Thus the fixed crop does not establish
an improvement here; its accepted-set average alone hides substantially lower
coverage. This does not rank every crop, zoom or stabilization strategy.

## Latest personal archive

All 37 original webcam windows replayed exactly before comparison. Replacing
only the POS source yielded 16 new estimates instead of 15, with both ranges
still approximately 49–86 BPM. The 15 common returned readings differed by at
most 0.187 BPM. The upstream source matched the reference adapter within
4.33×10⁻¹⁵ on these inputs.

There is no synchronized contact reference or raw video for this archive.
Consequently no personal accuracy, MAE or fixed-crop reconstruction is reported.
An extra returned number is not an accuracy gain.

## Decision

This check makes a gross POS source-arithmetic mismatch an unlikely explanation
for the current failures. It supports retaining the larger-face source while
diagnosing acquisition, shared processing and pulse-validity limitations. It
does not establish reliable performance across webcams or prove that camera
hardware alone is responsible. There is no source switch, tuning or promotion.

The remaining personal validation needs time-aligned reference observations and
raw source frames. Timestamped manual pulse marks could supply a coarse
comparison if no sensor is available, but would not be sensor-quality ground
truth. Camera-only measurements cannot independently validate their own pulse.

The separate [manual camera recording workflow](MANUAL_CAMERA_VALIDATION.md)
now saves lossless source frames and timestamped pulse clicks for that next
diagnostic step. It does not change the live estimator.

## Reproduce

Keep all downloads and results local. The source manifest includes the required
loader, cascade and license; no neural model or PyTorch runtime is required.

```bash
.venv/bin/python scripts/download_ubfc_sample.py \
  --manifest examples/public-demonstration/subject20/source.json \
  --output outputs/baseline-validation-data/subject20
.venv/bin/python scripts/download_ubfc_sample.py \
  --manifest examples/extraction-experiments/independent-baseline-upstream.json \
  --output outputs/baseline-validation-upstream
.venv/bin/python scripts/verify_reference_sources.py \
  --upstream-dir outputs/baseline-validation-upstream \
  --output outputs/baseline-validation-source-check
.venv/bin/python scripts/validate_independent_baseline.py \
  --data outputs/baseline-validation-data/subject20 \
  --upstream outputs/baseline-validation-upstream \
  --assets outputs/baseline-validation-upstream \
  --model models/face_landmarker.task \
  --samples outputs/webcam-skin-glare-1/samples.jsonl \
  --output outputs/independent-baseline-validation
```

The output folder must be new. The report retains every window, rejection,
reference eligibility decision, common-window comparison, crop/source fidelity,
input/code checksum and clock caveat. The model-backed pass is explicit and
separate from optional unit-test integration assets. No camera stream is opened.

Validation: 642 tests passed, with one optional model-backed test skipped. Source
and wheel builds passed. Two complete public-video passes reproduced every
public and personal comparison window exactly. The first restricted run failed
to initialize a macOS graphics service before extracting any frames; normal
system access allowed the offline MediaPipe pass. No webcam was opened, and no
recording, model or generated output is packaged or committed.
