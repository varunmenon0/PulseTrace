# Larger-face camera comparison

The `codex/rppg-recovery` branch can record a larger face-skin signal alongside
the existing twelve patches. By itself this is an opt-in diagnostic: it does not replace
the main displayed estimate, choose whichever method looks plausible, change
confidence defaults, or establish accuracy on your camera. Nothing is merged.

To explicitly select this signal for the main reading instead, see
[optional larger-face main mode](FACE_SKIN_PRIMARY.md). That separate option
retains abstention checks and compares POS/green on the same larger-face region.

## Run a new recording

From the repository root with the usual environment and Face Landmarker asset:

```bash
.venv/bin/pulsetrace webcam --model models/face_landmarker.task --seconds 60 \
  --face-skin-diagnostic --output outputs/webcam-face-skin-1
```

Use a new output directory for each attempt. Keep your face in view in steady,
diffuse light. The first completed window needs about 12.5 seconds, then updates
are spaced six seconds apart. Press Q or Esc to stop early.

Webcam capture now defaults to a 640×480 request with an aspect-preserving
processing bound. See [camera resolution](CAMERA_RESOLUTION.md) for the explicit
lower-resolution comparison command, actual-size logs, and native-mode override.

The original estimate remains at the top. The secondary **Larger-face comparison**
shows a completed-window experimental candidate or Unavailable. A missing main
reading can coexist with a secondary candidate; that does not certify the
secondary value. Stalled capture or lost-face states clear the secondary value
instead of presenting a stale reading as current.

Only RGB averages, pixel counts, existing geometry and timing are saved. No camera
images, face crops, or video are saved or uploaded. The preview uses the existing
in-memory camera image. Neural models are not required for this POS diagnostic.

## What is compared

The larger signal uses a convex facial hull, eroded edges, and excluded eyes and
mouth, following the implementation already tested in the recovery benchmark.
It uses the original tracked landmarks on the exact same sampled frame. One
spatially averaged RGB trace is converted to POS before estimating BPM; twelve
separate BPM votes are not required for this comparator.

Both paths retain the original selected support, 40–200 BPM filtering, spectral
cutoff, motion exclusions and lookahead. At least two original parent regions
must be usable. If any larger-face sample on the selected interval is missing,
the comparator is unavailable for that window; it does not shorten the support
or fill missing skin samples. The larger ROI is a distinct extraction choice and
may include pixels outside the original three parent masks.

This implements the larger-face baseline first. It does not add spectral
clustering or learned region weighting. Existing uncertainty and method-agreement
rules still govern the original main display. Agreement between the two paths
is not independent pulse validation.

## Inspect or replay

`stream-summary.json` contains separate `face_skin_diagnostic.finalized_windows`
and `candidate_windows` counts, with `applied_to_primary: false`. Each window in
`stream.jsonl` contains `quality.face_skin_pos`, including its BPM, status,
unavailable reason, peak fraction, and actual analysis interval.

```bash
.venv/bin/pulsetrace replay-samples outputs/webcam-face-skin-1/samples.jsonl \
  --verify-batch --output outputs/webcam-face-skin-1-replay
```

Replay recreates both estimates without a camera. Batch verification checks the
new diagnostic as well as the existing main estimate. Older archives cannot
supply the new larger-face pixels, so they remain unchanged and cannot recreate
this comparison. A new recording with the flag is required.

Diagnostic recordings use sample archive schema 3, with an explicit face-skin
entry on every frame, including missing measurements. It can coexist with the
optional background recording. Schema 1/2 still work as before; older software
that supports only those versions rejects schema 3. Use this branch to replay
the new recordings. Disabling the option preserves the existing recording format.

## Validation and limits

Tests compare all original measurements and main window events with and without
the extra signal, round-trip schema 3 with/without background, reject missing
archive fields, check missing-sample abstention, and verify diagnostic batch parity
and stalled-preview rendering.

An existing public subject-25 video exercised actual face tracking and sampling:
nine completed windows, eight larger-face candidates. The video replay passed
same-sample batch parity and its archived averages recreated the diagnostics.
This is a plumbing check on development data, not a new accuracy benchmark,
personal-camera validation, or throughput claim. The raw recording, diagnostic
outputs and UI check image remain uncommitted.

The full local suite passed 418 tests, with one optional portrait-backed test
skipped; source and wheel builds passed. All nine public-video primary window
events match a replay with the new diagnostic removed, and all nine diagnostic
events match their saved-sample replay exactly. These checks establish processing
parity, not physiological accuracy.

The earlier [reference/validity study](REFERENCE_VALIDITY.md) documents unresolved
lighting and noise controls and unreviewed contact-reference limitations. A
simultaneous independent sensor reference is needed to score your camera's
window-by-window accuracy. A manual count can support only a coarse session
average; no setting is tuned to an expected resting BPM. The fresh cohort remains
untouched.
