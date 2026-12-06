# Paired skin and glare screening

This is an optional recording experiment on `codex/rppg-recovery`. The displayed
heart rate still uses the original larger-face mean. No estimator, camera,
motion, timing, filter, cutoff or agreement default changes; nothing is merged.
Only one alternative is sampled when this profile is selected. The earlier
fractional/stabilized masks are not computed alongside it.

## Fixed comparison

The [protocol](../examples/extraction-experiments/skin-glare-protocol.json) was
committed as `9965821` before running the screening comparisons. Both means use
the original integer-rounded facial hull, erosion, eye/mouth holes and native
camera pixels. The alternative removes clipped channels above 250, luminance
below 35 and colors outside fixed full-range BT.601 Cb 77–127 / Cr 133–173.
Endpoints are included. At least 30 retained pixels are needed; otherwise the
alternative is missing, with no baseline substitution.

The fixed color limits follow the inspected public
[Bodly widget](https://bodly.app/_next/static/chunks/4028-72ec145f3488da73.js).
[pyVHR](https://github.com/phuselab/pyVHR/blob/a6270f04a97f05a13d145dd0a5e8c8df48d8bd62/pyVHR/extraction/sig_extraction_methods.py)
also screens pixels before averaging, with different rules. This is an
independent single-factor implementation, not a reproduction of either complete
pipeline. In particular, this experiment recomputes color membership each frame;
it does not use the reviewed widget's geometry-keyed membership cache.

These limits do not establish which pixels are human skin. They can remove
valid skin under different pigmentation, white balance or lighting, and can
retain unsaturated glare. No thresholds depend on a manual or expected BPM.

## What the checks found

The 42 rendered, floating-point challenges are separate from natural video:

| Synthetic cases | Original mean | Screened mean |
|---|---|---|
| 32 with an injected pulse | 32 estimates | 32 estimates |
| 10 with no injected pulse | 0 estimates | 2 false estimates |

The pulse cases cover 48, 84, 126 and 174 BPM at 15 and 30 FPS, with three warm
base colors and a separate clipped-patch condition. The pulse-absent cases cover
flat colors, moving clipped glare and opposing local color changes around a
chroma boundary. Those local changes cancel in the original mean but change
which pixels the screen keeps, creating false candidates near 126 BPM at both
frame rates. Thus hard pixel selection can itself generate a periodic signal.
This counterexample blocks default promotion on current evidence. Retaining
injected synthetic rates does not establish physiological accuracy.

Reproduce without a camera, using a new analysis folder:

```bash
.venv/bin/python scripts/evaluate_skin_screening.py \
  --output outputs/skin-screening-synthetic-1
```

The report includes every candidate/rejection, separate pulse-present and
pulse-absent counts, injected rates only for generation/scoring, RGB/source
checksums, retained fractions and maximum membership changes. Both traces share
timestamps, POS/green, interpolation, filters, band and acceptance rules. No
missing samples are repaired or shortened away. These are sampling/extraction
fixtures, not camera, tracking, skin-diversity or throughput benchmarks.

## Record a paired natural session

Stop the browser camera probe first. From the repository root, use a new folder:

```bash
.venv/bin/pulsetrace webcam --model models/face_landmarker.task --seconds 90 \
  --capture-size 640 480 --face-sampling-comparison skin-glare \
  --output outputs/webcam-skin-glare-1
```

For the first 45 seconds, sit still with reasonably even face lighting. For the
next 45 seconds, move the light to one side while keeping your head and camera
position fixed. Note the approximate change time and any movement. An
approximate manual BPM is context only, not a synchronized per-window reference.
This recording diagnoses selection behavior; the preview does not display the
screened alternative or claim it improves the result.

The numeric `face-sampling.jsonl` sidecar has one `skin_glare` trace plus original
and retained pixel counts, disjoint clipping/dark/chroma removal counts, and
classification-change fractions on consecutive overlapping original masks.
This overlap is measured in image coordinates, not matched physical skin points.
Membership history clears on face loss, invalid inputs, format changes or gaps
over 0.25 seconds. No camera frames, crops or full landmarks are saved.

## Audit the recording

```bash
.venv/bin/python scripts/audit_face_sampling.py \
  outputs/webcam-skin-glare-1/samples.jsonl \
  --output outputs/webcam-skin-glare-1-analysis
```

The same audit still accepts existing version-1 geometry recordings. It checks
completed-session hashes, configuration, timestamps, pixel-count consistency,
unchanged original outline area, baseline replay and batch parity before
comparison. Both sources use original selected support and parent motion gates.
A missing screened sample withholds that entire comparison window; it cannot
choose different support or fall back to original RGB. `comparison.json` reports
all windows, counts, removal fractions and membership-change distributions.
Availability and spectral agreement alone are not pulse validation, and no
automatic source selection or live promotion occurs.

Validation: 637 tests passed, with one optional model-backed test skipped. Source
and wheel builds passed. All 161 saved natural-video windows reproduced exactly
and passed same-sample batch checks; the existing version-1 geometry recording
also reproduced its original audit counts. These checks establish preservation
and recording behavior, not natural-video screening accuracy.
