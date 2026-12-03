# Controlled flashlight comparison

The recovery branch includes a guided **off → on → off** recording comparison.
It tests whether changing one light changes the observations, using the existing
larger-face estimator. It does not change filters, thresholds or live decisions.
Nothing is merged.

## Prepare

- Leave the camera, screen brightness, room lights and your position fixed.
- Put the flashlight in a fixed position. Use a steady beam in the middle run,
  preferably bounced off a wall. Change its on/off state only between runs.
- Keep the small top-left background box on a stationary surface, away from your
  face and screens. Record where the flashlight is aimed when prompted. If it
  lights only your face, the background may not see the same change.
- Keep still and avoid talking during each recording. Use a comfortable position
  you can maintain for three one-minute runs.

## Run once and follow the prompts

From the repository root:

```bash
.venv/bin/python scripts/record_lighting_comparison.py \
  --model models/face_landmarker.task \
  --output outputs/lighting-comparison-1
```

The script asks for flashlight placement, then guides:

| Run | Flashlight | Recording |
|---|---|---|
| A1 | Off | 60 seconds |
| B | On, steady | 60 seconds |
| A2 | Off again | 60 seconds |

Press Enter to start each run after setting the light. After each recording,
enter an approximate manual BPM average **if you measured it during that run**,
or press Enter to skip. The value is saved separately and never passed to the
estimator. It is not a synchronized window-level reference.

The main readout remains experimental larger-face POS, with the existing
POS/green disagreement flag. The request/processing limit is 640×480. The source,
sampling, twelve-second windows, six-second updates, half-second lookahead,
0.35 spectral cutoff, motion gates, background box and tracking options are
fixed identically across all three runs. Camera automatic exposure and other
device processing can still adapt; they are not locked by this comparison.

The script compares diagnostics automatically after all three runs finish.
Expect three minutes of recording plus setup and analysis time. No video or
camera images are saved; archives contain sampled RGB means, geometry and
numeric tracking observations. Files stay local.

Each preview runs in a separate Python process. That process exits before the
controller asks for a Terminal response. A development macOS hang report showed
the old single-process recorder waiting in `input` after a successfully saved
capture. That is consistent with GUI event processing being paused during the
Terminal prompt; [OpenCV documents the need to process HighGUI events](https://docs.opencv.org/4.x/d7/dfc/group__highgui.html).
The controller now never opens the camera or preview itself. A worker failure or
two-minute worker timeout stops the sequence and preserves saved files. Tests
exercise real subprocess creation with a harmless worker; an actual native-camera
retest remains a hardware check, not a claim established by these fixtures.

## Recover a stopped comparison

If a complete condition was saved before a timeout, and the original setup is
still in place, continue the same comparison:

```bash
.venv/bin/python scripts/record_lighting_comparison.py \
  --model models/face_landmarker.task --resume \
  --output outputs/lighting-comparison-1
```

The command checks the original model and protocol, camera index, estimator
provenance, complete sample/event summaries and tracking checksums before any
new capture. It skips validated completed conditions, keeps their original files
byte for byte, and asks for an optional missing manual reference in Terminal.
Completed files can also recover a stale `recording` journal entry. Partial,
modified, reordered or incompatible recordings are rejected before opening the
camera. Resuming an already finished comparison is rejected as well.

The manifest retains the original recorder hash and adds a timestamped resume
entry. Reports identify legacy versus isolated capture processes and retain
resume notes. The pause is an additional time/setup confound, so this is not an
uninterrupted controlled trial. If you moved the camera or changed the setup,
omit `--resume` and start all three runs in a new output folder instead. Existing
data are never silently substituted from a different comparison.

Analysis retries use a new numbered analysis folder rather than overwriting an
earlier report. Original condition folders remain unchanged.

## Files and checks

`comparison.json` records the frozen [protocol](../examples/lighting-comparison/protocol.json),
model and recorder hashes, condition order, placement notes, optional manual
averages, capture progress and archive checksums. New recordings live in `a1/`,
`b/` and `a2/`. Analysis is written under `analysis/`, ending in
`analysis/comparison-summary.json`.

The recorder refuses an existing output folder before opening a camera. To
repeat, use a new folder such as `outputs/lighting-comparison-2`. Early stopping
keeps the partial original files and stops the sequence; a consumed sample must
reach at least second 59 for each requested one-minute capture to complete.
The recorder does not fill an incomplete condition from an earlier session.
If analysis fails after capture, all three recordings remain available for
inspection; their originals are not overwritten.

The comparison checks distinct, unchanged sample archives; complete condition
records; matching code/package provenance, estimator settings, requested and
delivered/processed dimensions, and diagnostic configuration. An inconsistency
stops analysis rather than treating incompatible runs as comparable. Capture
cadence, frame replacement and tracking availability are reported separately,
including changes caused by extra diagnostic work or camera mode adaptation.

Every original window must replay identically. The lighting audit uses the
original selected **raw** timestamps. In larger-face mode it checks identical
face/background resampling grids. This fixes an audit-only endpoint issue: the
face's processed final timestamp can precede the last raw sample used for
interpolation. Dropping that raw sample could miss a missing background
measurement. The fix does not alter any pulse estimate or live display.

Tests exercise mocked capture ordering, references kept separate, cancellation,
partial runs, output preservation, mismatched settings/dimensions, duplicate or
modified archives, aligned grid checks and a final raw background sample beyond
the processed endpoint. Synthetic archives also exercise the actual replay,
lighting and tracking audit functions together. These are plumbing tests, not
completed human flashlight trials.

Validation: the full local suite passed 495 tests with one optional portrait-backed
test skipped. Source and wheel builds passed. The corrected lighting utility also
reproduces all eight exact-support background calculations from the preceding
diagnostic recording, including the same three overlap observations.

## Read the result

The report keeps displayed, uncertain and unavailable counts; the displayed
mean/range; POS/green agreement versus POS-only readings; background overlap;
tracking observations; and capture timing separate for A1, B and A2. Every
finalized window and abstention remains in its condition's denominator. Displayed
means summarize overlapping accepted windows, not a time-weighted pulse record.

Compare B with both off runs. Returning toward A1 after switching off is useful
evidence for a lighting-related hypothesis, but time drift, changing pulse,
startup adaptation and tracking remain possible explanations. Separate
acquisitions are not matched frames across conditions; within each window, face
and background share exactly the same selected raw samples and filters.

Background overlap is an ambiguity observation, not proof of a false pulse or
a lighting diagnosis. No overlap is not proof of a pulse. Manual averages cannot
score individual windows, and spectral agreement is not independent physiological
validation. The script selects no winning method, fits no expected BPM, promotes
no new estimator and leaves the fresh public cohort untouched.
