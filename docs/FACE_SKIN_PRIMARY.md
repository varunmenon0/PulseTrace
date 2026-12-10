# Larger-face live estimate

On `codex/rppg-recovery`, the `webcam` and video `replay` commands now default to
larger-face POS. The normal path samples no patches and computes no regional or
patch spectra/votes. Original parent-region geometry and color means remain for
the unchanged motion and sample-validity checks. This is an estimator choice,
not an established accuracy result. Nothing is merged.

## Test with your camera

From the repository root:

```bash
.venv/bin/pulsetrace webcam --model models/face_landmarker.task --seconds 60 \
  --output outputs/webcam-controls-1
```

Keep your face in view in steady, diffuse light. Preparation first waits for
three seconds of uninterrupted face tracking, then checks supported camera locks.
The first analysis needs another 12.5 seconds of video; subsequent windows refresh
every two seconds. Use a new output directory. A separate **Scan progress**
percentage describes preparation and collection, not accuracy or signal quality.
An analysis can finish without an accepted heart-rate estimate.
The preview shows one **Estimated heart rate**, one status, and a red/yellow/green
**Signal quality** percentage. No competing BPM is displayed. No images or video
are saved. The larger-face RGB/geometry archive is recorded automatically;
`--face-skin-diagnostic` is not required with this mode.

On macOS, exposure, white balance and focus are locked where supported and the
reported modes are checked before the interface claims success. The session log
records each capability and observed mode. Unsupported or unverified controls
are labeled explicitly. Original modes are restored when capture stops; any
restoration failure is recorded. See [camera controls and testing](CAMERA_CONTROLS.md).

## Brief gaps in the preview

The webcam CLI retains the most recent accepted estimate through a brief spectral
rejection or POS/green disagreement. It uses only previous windows from the same
session. The maximum age is six seconds from that accepted window's source-time
observation, including the time before the gap. Repeated rejected windows never
restart that timer. There is no stored resting rate, median substitution or
expected-BPM prior, and a new accepted window replaces the value immediately.

A retained number is gray, titled **Last heart-rate estimate**, and labeled
**Updating · showing last estimate**, with the age of its last update. The signal
quality is still from the latest completed window; an uncertain window shows a
dash. The old window's quality score is never carried over as current confidence.

Face loss, capture stalls, session/format resets, initialization, image-stability
blocks and original tracking/analysis failures clear the retained value. It also
expires when six seconds pass. No number is supplied before an accepted window.
`--hold-seconds 0` disables retention; the permitted range is 0–12 seconds.
Direct engine calls and saved-sample replay retain their strict measurement states.

Window events and estimated-window counts do not change: rejected windows still
have a missing BPM. Only preview/console `state` events can have `status: retained`,
with `measurement_status`, `measurement_bpm: null`, and `held_estimate` recording
the source window, age and expiry. Session metadata records `display_hold`.
This presentation behavior does not correct an accepted outlier or establish
greater measurement availability or accuracy.

Use `--primary-source patches` for the original research estimator. Add
`--comparison-diagnostics` to larger-face mode only when the full patch/region
comparison is needed in the log. Face-skin mode requires `--method pos` (default).

## Signal quality percentage

The percentage is the unchanged POS `peak_fraction` multiplied by 100 and rounded:
power within ±0.15 Hz of the strongest peak, divided by total 40–200 BPM power.
It measures spectral concentration, not a calibrated probability that the BPM
matches a human pulse. Periodic lighting can still score highly. No composite
confidence formula, expected BPM, or new acceptance threshold is introduced.
The percentage does not change any estimator decision.

The color interpolates from red at 35% and below, through yellow at 60%, to green
at 85% and above. These are presentation landmarks only. Face loss, stalled
capture, initialization and withheld estimates clear the score to a dash. A
spectrally rejected window can show its low score while the BPM remains missing.

Normal operation computes larger-face POS plus a green-channel agreement check:
up to two signal analyses per completed window, instead of the previous 32.
With agreement explicitly off, it computes only POS. This is a count of avoided
work, not a measured camera-throughput claim. Sampling skips patch partitioning
and means; parent and larger-face RGB, areas and geometry remain exactly equal
on the paired generated-frame check.

The refactor was compared against the previously saved development results in
seven larger-face archives: all 56 selected window outputs, including spectra,
raw/display BPM, rejection reasons and actual support, match exactly after
removing comparison-only fields. Availability stays 38/56 overall and 18/24 in
the latest off/on/off sessions. This preserves the prior behavior; it does not
claim improved physiological accuracy or near-universal availability.

New archives record `comparison_diagnostics: false` and `patch_measurements:
false`. Their schema-compatible patch fields are explicitly missing (`null` RGB,
zero area), and an attempt to replay them as a patch estimator fails clearly.
Older archives restore their original comparison mode when that setting is
absent. To replay an older larger-face capture through the lean path, use:

```bash
.venv/bin/pulsetrace replay-samples outputs/lighting-comparison-2/a2/samples.jsonl \
  --no-comparison-diagnostics --verify-batch --output outputs/face-clean-replay
```

The costly batch comparison runs only when `--verify-batch` is requested; normal
measurement uses the smaller path. The optional temporal stability policy remains
off by default.

Validation for this refactor: editable installation passed; 535 tests passed
with one optional model-backed test skipped. Source and wheel builds passed.
The command-line lean A2 replay retained 6/8 displayed estimates and passed
same-sample batch verification. The single-BPM layout was rendered and visually
checked using generated test values without opening the camera.

## Decisions and quality checks

The larger-face mask, POS extraction, 40–200 BPM band, 0.35 spectral cutoff,
12-second windows, half-second motion lookahead and original parent-region motion
exclusions remain the same. The webcam CLI now refreshes every two seconds;
video replay and the engine API retain the legacy six-second default. At least two parent regions
must pass their quality gate. Every larger-face sample on the chosen support
must be available. There is no relaxed cutoff, automatic source selection,
patch fallback, expected-BPM prior, or smoothing of rejected windows.

The default `--agreement-policy flag` compares larger-face POS with **green from
the same larger-face RGB trace**, on the same selected interval and with the
same filtering and cutoff. A difference greater than the existing five-BPM
tolerance produces **Uncertain** with no new window BPM, and preserves the
raw POS candidate in the log. The webcam may briefly retain an explicitly labeled
previous estimate as described above. If either method has no candidate, the check reports
insufficient estimates; as in the original policy, this does not by itself reject
an otherwise available POS candidate. This behavior is explicitly logged.

The patch-mode POS/green check remains unchanged. The new mode does not reuse
patch agreement to certify a different region's signal. Both agreement checks
are engineering heuristics; neither establishes that a spectral peak is a pulse.

Lost face-skin tracking or a stalled camera clears the main reading. A completed
window can be unavailable because of motion, missing samples or a diffuse
spectrum. It never switches to the patch result to fill a gap.

## Replay and inspect

Replay a previous larger-face recording with the new selection:

```bash
.venv/bin/pulsetrace replay-samples outputs/webcam-face-skin-640-1/samples.jsonl \
  --primary-source face-skin --verify-batch \
  --output outputs/webcam-face-primary-640-1-replay
```

New archives store the selected source in `configuration.primary_source`.
Subsequent `replay-samples` restores it unless explicitly overridden. Archives
without the field retain the original patch default. Schema 1/2 archives cannot
recreate unrecorded larger-face pixels and reject this source before replay.

Window logs contain `quality.primary_source`, `face_skin_pos`, and, with flagging
enabled, `face_skin_green` and `method_agreement.source`. Only comparison mode
adds `patch_comparison` and `pulse_methods` for the original patch decisions.
Main `support` is `face_skin` rather than patch names, and
its analysis interval records the actual larger-face analyzed support. With
flagging enabled, `raw_bpm` and `display_bpm` distinguish the candidate from the
display decision. Summary candidate counts and displayed counts are separate;
`face_skin_diagnostic.applied_to_primary` is true in the new mode.

Tests and `--verify-batch` check processing parity using the same samples.
Synthetic fixtures exercise source selection and abstention separately from
natural-video observations. A user-reported session average is a coarse reference;
overlapping windows are not independent validation measurements. No thresholds
are fitted to an expected resting heart rate. Personal recordings and reports
stay local and uncommitted.

## Missing-reading investigation

The latest two-second development capture displayed 14 of 21 windows. All 21
passed the original motion/support checks; five had diffuse spectra and two
had POS/green disagreement. Four diffuse windows retained a strongest peak near
57 BPM with substantial competing peaks; the fifth favored a peak near 48 BPM.
This supports inspecting the input signal before relaxing a cutoff. A coarse
session-average reference is not used to rank or select these candidates.

Previously fixed filter profiles and a separate POS overlap-weighting comparison
were run on identical selected frames, support and gates in both available
development archives. Counts below are displayed / total windows:

| Processing | Earlier capture | Latest capture |
|---|---:|---:|
| Current baseline | 4 / 8 | 14 / 21 |
| First-order bandpass | 3 / 8 | 12 / 21 |
| Smoothness-prior detrend, current filter | 4 / 8 | 14 / 21 |
| Smoothness prior plus first-order filter | 5 / 8 | 12 / 21 |
| Constant POS overlap-add normalization | 4 / 8 | 14 / 21 |

[rPPG-Toolbox POS](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/unsupervised_methods/methods/POS_WANG.py)
and [pyVHR POS](https://github.com/phuselab/pyVHR/blob/master/pyVHR/BVP/methods.py)
accumulate overlapping segments. The isolated comparison replaces PulseTrace's
varying overlap-count divisor with the fixed segment length. Projection,
coefficient, segment length, filters, resampling, trim and spectral gates are
unchanged; this is not a reproduction of either full upstream pipeline.

That source comparison also repeated the complete existing synthetic stress
grid: both variants displayed 336/720 pulse-present cases, with 300 within five
BPM and 36 wrong by more than five. Both produced 12/60 false displays in the
separate pulse-absent controls. These are synthetic RGB fixtures, not natural
video or camera accuracy results. Baseline larger-face diagnostics and display
decisions reproduced exactly on all 29 natural windows. No tested change fixes
the latest gaps, and none is promoted to live use.

The current archives lack independent background light and image-motion traces,
so they cannot identify a unique lighting or sampling cause. The next
[diagnostic recording](LIGHTING_REFERENCE.md#audit-a-recorded-session-without-the-camera)
collects those observations without adding a live veto or another estimator.

The optional [paired mask experiment](FACE_SAMPLING_COMPARISON.md) now records
fractional and stabilized larger-face sampling on the same frames. It keeps the
current mask as the live source until a paired evaluation supports a change.

## Optional two-window confirmation

```sh
.venv/bin/pulsetrace webcam --model models/face_landmarker.task --seconds 60 \
  --confirm-readings --output outputs/webcam-confirm-1
```

Use a new output folder for each run. After preparation and the first complete window, the display waits for two consecutive estimates within 5 BPM. With the default update interval this adds at least two seconds. A brief gap or an unconfirmed change can show the last confirmed estimate with its age for less than six seconds. Use `--hold-seconds 0` for a blank display during these gaps. Face loss and capture stalls clear confirmation. The window log still contains the original measurement decisions. The state log records what the preview actually showed. [Same-recording comparison](RGB_SOURCE_INVESTIGATION.md#bodly-inspired-motion-sampling-and-display-replay)

## Optional four-second regional tiebreak

```sh
.venv/bin/pulsetrace webcam --model models/face_landmarker.task --seconds 60 \
  --agreement-policy regional-tiebreak --confirm-readings \
  --output outputs/webcam-regional-tiebreak-1
```

When larger-face POS and green disagree, the tiebreak checks the last four seconds of the original clean window. If at least two of the forehead and cheek rates are within 5 BPM of the larger-face POS estimate, the policy accepts that original estimate. All three regions must have usable support in the original window. A conflicting estimate that fails the check remains uncertain. The command above also waits for two consecutive estimates within 5 BPM before displaying a fresh number.

The window log retains both methods' original estimates and records the decision under `quality.method_agreement.regional_support` whenever the tiebreak runs. Sample replay restores the archived policy. To compare an older archive, run `replay-samples` with `--agreement-policy regional-tiebreak --verify-batch` and a new output directory. [Replay results and accuracy limitations](RGB_SOURCE_INVESTIGATION.md#harmonic-quality-and-four-second-regional-confirmation)

## Optional contour fallback for weak signal

```sh
.venv/bin/pulsetrace webcam --model models/face_landmarker.task --seconds 60 \
  --agreement-policy regional-tiebreak --contour-fallback \
  --output outputs/webcam-contour-1
```

Use a new output folder. This mode measures the forehead and cheek contours on each frame and considers a contour BPM only when larger-face POS fails the spectral quality check. A fallback needs a strong contour signal and must be within 5 BPM of the median of two or three recent larger-face estimates with at least 55% spectral concentration. Older readings expire after 12 seconds. The fallback's own readings never become reference points.

The preview labels accepted fallback readings. The summary reports `contour_recovered_windows`. Sample replay restores the policy using archived RGB means. The raw larger-face result remains available in the window log. [Offline comparison](RGB_SOURCE_INVESTIGATION.md#quality-filtered-reference-windows)

## Smoother webcam display

The webcam shows the median of up to three fresh readings from the past six seconds. It starts with the first eligible reading and uses additional readings as they arrive. During a brief gap, the previous displayed median can appear with its age under the existing hold policy. Face loss, capture stalls and session resets clear the history.

The preview labels a median based on multiple readings **Smoothed heart rate**. The state log records both the displayed BPM and the current measured BPM. The window log remains the source for the original estimates and replay. Add `--no-smooth-readings` to see each eligible reading directly.

## Live camera feedback

The preview and console show one actionable camera hint at a time, including during preparation. PulseTrace can flag a very dark feed, an apparently blocked lens, low delivered resolution, uneven light, movement, slow sampling, and a weak pulse signal. A possible forehead obstruction is inferred when both cheeks look usable and the forehead is missing or much darker. Lighting and obstructions can look similar on camera.

These hints use thumbnails, tracked regions and the current measurement state. The delivered-resolution hint uses the incoming camera image before any software resizing. Short changes are filtered before new warnings appear. State events record the reason and the numeric observations behind it.
