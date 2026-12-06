# Paired larger-face sampling experiment

This optional experiment on `codex/rppg-recovery` records three color traces
from each consumed frame. The original mask still supplies the live BPM. No
change is merged into `main`.

Use `--face-sampling-comparison skin-glare` for the separate
[single-alternative skin/glare experiment](SKIN_GLARE_COMPARISON.md). Omitting
the profile name retains the geometry experiment described here. Its version-1
recordings and audit remain supported.

- **Baseline:** current larger-face mask and current tracking.
- **Fractional:** approximate pixel coverage from a cropped 4× mask, without
  resizing or temporally filtering the camera's RGB values.
- **Stabilized fractional:** the same sampler with a speed-adaptive One Euro
  filter on boundary geometry. Eye/mouth holes use current tracked positions
  in both alternatives so those exclusions do not lag.

The [fixed protocol](../examples/extraction-experiments/face-sampling-protocol.json)
specifies parameters and comparisons. The filter follows the
[authors' algorithm](https://gery.casiez.net/1euro/); its frame-normalized geometry
parameters are fixed before a natural recording, not chosen from a reported BPM.
This is not an implementation of MediaPipe's built-in single-face smoother.
The existing two-face ambiguity rejection remains intact. Geometry history resets
on face loss, invalid landmarks, image-format changes and gaps over 0.25 seconds.

## Record once

Keep one face in view under steady lighting, with your camera and screen
brightness fixed. Use a new output folder:

```bash
.venv/bin/pulsetrace webcam --model models/face_landmarker.task --seconds 90 \
  --face-sampling-comparison --tracking-diagnostics \
  --background-roi 0.02 0.02 0.12 0.12 \
  --output outputs/webcam-face-paired-1
```

The usual single-BPM preview and six-second display hold are unchanged. The
optional comparison adds sampling work; the capture summary reports frame
replacement, sample gaps and sampling times so any slowdown stays visible.
The normal path does not sample the alternatives. No video or full facial
landmark arrays are saved.

Alongside the existing files, `face-sampling.jsonl` stores alternative RGB means,
weighted pixel areas and missing-data reasons. Its records match post-preparation
`samples.jsonl` timestamps exactly. Configuration and file checksums are saved in
the session metadata/summary. The ordinary archive remains schema 3 and retains
only the original mask as its primary source.

## Compare without a camera

```bash
.venv/bin/python scripts/audit_face_sampling.py \
  outputs/webcam-face-paired-1/samples.jsonl \
  --output outputs/webcam-face-paired-1-analysis
```

The audit verifies checksums, configuration, timestamps, baseline replay and
batch parity before comparing. All alternatives receive the original selected
raw support, parent-region exclusions, resampling, POS/green extraction, bandpass,
spectral cutoff and disagreement policy. Missing alternative samples make that
window unavailable; they are not substituted, interpolated across or trimmed
away to find a more favorable interval. Retained preview values are not counted
as new estimates.

`comparison.json` reports every window, candidate, rejection and method count.
It accepts no expected/manual BPM and does not select a winner or alter live
settings. Existing recordings contain only color averages, so this experiment
requires a new capture; it cannot reconstruct masks on old camera frames.

Synthetic checks establish implementation behavior, not human pulse accuracy.
The smoother can lag real motion or alter which tissue is sampled. Natural
reference measurements and repeated sessions are still needed before changing
the default mask. No availability or accuracy gain is established yet.

## Synthetic observations

Fixed-geometry rendered color-modulation fixtures at 48, 84, 126 and 174 BPM
retained their injected rates with all three masks. A static no-pulse fixture
produced no candidate. These isolate sampling/extraction behavior; they are not
a tracking, camera-throughput or physiological benchmark.

The separate adversarial fixture uses a static spatial color gradient and
artificial 0.4-pixel landmark motion at 2.1 Hz, with no pulse. Both alternatives
produced false candidates near 126 BPM; the rounded baseline mask stayed fixed
and produced no candidate in that fixture. Thus fractional/smoothed boundaries
can also expose color changes from tracking error that integer rounding suppresses.
This regression blocks promotion of either alternative on the current evidence.
The recording comparison remains optional and the default mask stays unchanged.

Validation: 604 automated tests passed with one optional model-backed test skipped.
All 124 finalized windows across five existing natural recordings reproduced
their original results exactly and passed same-sample batch verification.
These checks preserve the baseline; natural alternative-mask results still
require a new paired capture.
