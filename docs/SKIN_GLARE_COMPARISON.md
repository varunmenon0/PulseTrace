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

## Natural lighting comparison and research follow-up

Reviewed December 6, 2026. The user confirmed a lighting change at approximately
45 seconds while keeping head and camera fixed. The completed capture contains
37 overlapping 12-second windows at two-second steps; these are not 37 independent
trials. Hash checks, baseline replay and same-sample batch verification passed.
The screened trace was recording-only throughout.

| Same-frame result | Original mean | Screened mean |
|---|---:|---:|
| New displayed-policy estimates / 37 | 15 | 17 |
| Spectral rejections | 14 | 13 |
| POS/green disagreement flags | 8 | 7 |
| Range of returned estimates | 49.1–85.6 BPM | 49.6–85.8 BPM |

These are availability and candidate-range observations, not accuracy scores.
The manual session approximation is not synchronized to individual windows and
is not used to select a frequency. Windows ending by 45 seconds yielded 5/15
original estimates; windows starting after 45 seconds yielded 7/16. Six windows
straddled the planned change and are kept separate. Poor original results were
already present before the observed illumination transition.

Host acquisition averaged 29.94 reads/second, with no sample-queue drops or
session resets, four frames replaced before sampling and about 10.2 ms mean
tracking/sampling time. No windows had buffered motion/area exclusions. These
measurements do not indicate processing overload or excessive motion abstention;
they do not prove unique sensor exposures or accurate tissue tracking.

The mean pixel-removal fractions were 1.57% clipped, 0.62% dark and 2.87% outside
the chroma bounds. Median retention was 95.14%. Color steps reached about 31%
between adjacent sampled frames during the transition around 38–44 seconds;
the classification-flip fraction reached 33.4%. The screened trace still showed
unstable candidates. These observations do not establish whether a particular
candidate was caused by illumination, exposure processing or mask changes.

Ten of the 15 accepted original estimates lacked a usable green candidate.
The existing disagreement flag only withholds a POS candidate when a second
candidate exists and conflicts; absence of conflict is not independent
confirmation. Both methods use the same camera pixels. The percentage is power
concentration around the selected peak, not probability of a human pulse or
measurement accuracy. Retaining a previous displayed value does not validate it.

The core signal, face-skin, recovery, streaming, regional-quality and agreement
source files are byte-identical to pre-screening commit `c08c628`. The research
follow-up changes no runtime code, parameters, source selection or display rules.

### What the literature supports

- The original [POS paper](https://pure.tue.nl/ws/portalfiles/portal/31563684/TBME_00467_2016_R1_preprint.pdf)
  assumes a single light spectrum that stays constant and describes vulnerability
  to inhomogeneous illumination spectra. Its benchmark SNR uses a separate
  contact reference to locate the cardiac frequency, unlike concentration around
  a camera-selected peak. This supports investigating photometric contamination;
  it does not identify the lamp spectrum in this recording.
- [Robust heart rate from fitness videos](https://pure.tue.nl/ws/files/64005783/wangrobu2017.pdf)
  studies multiple light sources and specular disturbances, and shows why very
  low intensity and clipping are both problematic. Removing a few saturated
  pixels cannot correct every form of illumination interference.
- [Dedicated Exposure Control for Remote Photoplethysmography](https://doi.org/10.1109/ACCESS.2020.3003548)
  experimentally studies exposure optimization at 30 FPS. Related
  [smartphone camera calibration research](https://www.frontiersin.org/journals/digital-health/articles/10.3389/fdgth.2023.1301019/full)
  identifies nonlinear camera processing as a measurement issue. The latter is
  contact camera PPG; applying its mechanisms to this MacBook is a hypothesis,
  not a demonstrated diagnosis.
- The controlled [lighting/frame-rate study](https://www.mdpi.com/1424-8220/21/24/8357)
  found light direction mattered and HRV metrics changed little above 30 FPS in
  its setup. It involved only three young men and focused on beat intervals/HRV;
  it is not evidence that all webcams work at 30 FPS or that 60 FPS fixes this run.
- [Spatial-redundancy research](https://pure.tue.nl/ws/files/4010459/711744906924041.pdf)
  uses motion-compensated skin measurements and spatial pruning. A stable face
  box or smoothed overlay does not by itself establish consistent tissue/color
  sampling. The current run has no independent image-motion diagnostic or saved
  video to separate tracking error from actual local movement.

Apple documents additional [video effects](https://support.apple.com/en-us/105117)
that alter face lighting/framing. A read-only query after this recording found
Studio Light, Portrait, Center Stage and background replacement disabled in the
queried Python context. No capture session was opened. This does not reconstruct
the historical capture state or the browser's separate state and is not evidence
that an effect caused this failure.

### Research decision

Neither more returned numbers, a lower cutoff, holding old values nor a change
in FPS establishes improved pulse recovery. The current evidence supports
photometric/source ambiguity as a leading explanation and identifies limited
pulse-validity evidence in the acceptance policy. It does not isolate camera ISP,
lamp flicker, illumination spectrum, subpixel sampling or a specific algorithm
error. The earlier filter, canonical-source and neural comparisons already
failed to establish a general recovery fix; see
[source fidelity](REFERENCE_SOURCES.md) and [recovery results](RECOVERY_RESULTS.md).

Before another feature, the next validation milestone should separate camera
input quality from algorithm correctness using the same recorded frames, an
independently checked reference implementation and synchronized pulse reference.
Keep the pipeline fixed and report wrong candidates as well as abstentions.
Existing averages cannot reconstruct exposure history, lamp flicker, skin
membership or alternative image processing. Detailed per-frame analysis and the
diagnostic figure remain under ignored local outputs; no recordings are committed.

The follow-up [independent same-frame baseline check](INDEPENDENT_BASELINE_VALIDATION.md)
executes pinned POS code on a public video/contact pair and the latest archived
face RGB. It leaves all live defaults unchanged and does not establish a
personal camera accuracy fix.
