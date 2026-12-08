# Streaming replay and local webcam prototype

The current live implementation lives on `codex/rppg-recovery`, separately from `main`.
It adds a rolling measurement engine and a local camera interface. It has not
established live-camera accuracy, inference throughput, or a browser application.

## Run a local camera session

From the repository root, install the project and acquire its verified model:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/download_model.py
pulsetrace webcam --model models/face_landmarker.task
```

Allow camera access when your operating system requests it. Use `--camera 1` to
select another camera. Press **Q** or **Esc** in the preview to stop. For console
use, run `--no-preview --seconds 60`, or stop with Ctrl+C. Keep a single face in
view in steady, diffuse lighting. The preview is local and frames are not saved.

The webcam command prepares for at least three seconds, then tries to lock
supported exposure, white-balance and focus modes on macOS. The preview reports
whether those modes were verified; unavailable controls use the existing camera
settings. Measurement starts after preparation, with a separate scan-progress
percentage until the first completed analysis. Each result uses a 12-second
window and the default refresh is two seconds. See [camera controls and the
60-second test](CAMERA_CONTROLS.md). These changes do not establish better accuracy.

The current default is larger-face POS with the existing parent-region motion
checks and continuous clean-support selection. The preview shows one BPM and
a color-coded signal-quality percentage. The percentage measures spectral
concentration, not probability of physiological accuracy. See
[larger-face behavior and exact preservation checks](FACE_SKIN_PRIMARY.md).
The preview also offers lighting/motion/framing hints based on existing sampled
observations; these hints do not change heart-rate acceptance. See the
[variable-capture review and browser control check](VARIABLE_CAPTURE_REVIEW.md).
The optional [skin/glare comparison](SKIN_GLARE_COMPARISON.md) records one extra
trace on identical frames without changing the live estimate.
`--comparison-diagnostics` enables research-only patch/region calculations;
`--primary-source patches` selects the original patch estimator. Neither changes
settings to match an expected heart rate.

The command writes three local files under `outputs/webcam/`:

- `stream.jsonl`: finalized readings, diagnostic details, and display-state events.
- `stream-summary.json`: final session counts and latest retained reading.
- `samples.jsonl`: timestamped RGB means, sampled areas, geometry measurements,
  and reset markers for every sample consumed by the engine.

On `codex/rppg-recovery`, `--primary-source face-skin --stability-policy flag`
optionally adds raw-image and temporal consistency checks. This experiment
withholds many otherwise available readings, preserves all raw candidates, and
remains off by default. See the [research, results and usage](LIVE_STABILITY.md)
before testing it. It does not establish a human pulse reference or correct BPM.

Camera images and full facial landmark arrays are not saved. The files contain
derived measurements, remain local, and are ignored by Git. Use `--output` to
choose a fresh folder for each capture. Samples dropped by the camera handoff
queue are not in the archive; their timing gaps remain observable. On stop, any
samples still queued but not consumed by the engine are not archived.

## Research patch signals and replayable samples

With `--comparison-diagnostics` or the original patch source, finalized readings
include `quality.pulse_methods.pos` and `quality.pulse_methods.green`. Each
contains twelve per-patch descriptions plus the quality-gated consensus outcome.
The normal larger-face path omits this work and these comparison fields.

Per-patch details include candidate BPM (or `null`), spectral peak, band power,
peak concentration, filtered signal variation, sample rate, warnings, and sample
availability. `signal_status` distinguishes flat signals, diffuse spectra,
band-edge peaks, missing samples, analysis errors, and available candidates.
`region_usable` and `eligible_bpm` show whether a candidate was excluded by its
parent region's existing quality decision.

The consensus description distinguishes too few valid patch candidates,
candidates from only one region, and failure to establish a unique majority
across regions. Zone voting also includes its existing within-zone decisions.
A spectral peak is an unvalidated frequency candidate, not a reference heartbeat.
No expected or usual BPM range is used to select peaks or change thresholds.

### Experimental method-disagreement display policy

New `webcam` and video `replay` CLI sessions default to `--agreement-policy flag`.
Both methods still run on the same selected support. If both have accepted
cross-region votes and they differ by **more than 5 BPM**, the window log
clears its BPM and records **Uncertain · methods disagree**. The webcam preview
can separately retain a labeled previous estimate for at most six seconds from
its original observation. See [brief-gap presentation](FACE_SKIN_PRIMARY.md#brief-gaps-in-the-preview).
Face-loss, stall, reset and original tracking failures still clear the number.

The 5 BPM value is reused from the existing method-agreement helper. It is a
fixed engineering choice, not a validated cross-method cutoff, and is not
adjusted to a subject's expected or usual rate. POS and green use the same RGB
data, so agreement does not constitute an independent reference measurement.
Their estimates are neither averaged nor substituted for one another.

If only the selected method has an estimate, it can still be displayed with the
label **Single-method estimate**; this policy does not require two-method support
for every reading. If only the other method succeeds, it is not used as a fallback.
`--agreement-policy off` explicitly restores the prior display behavior for comparisons.

For the larger-face source, the optional `--agreement-policy require` also
withholds a POS candidate when green has no accepted candidate. See
[required method support](REQUIRED_METHOD_SUPPORT.md) for the measured loss of
coverage, unchanged raw results and remaining false-positive limitations. The
default remains `flag`.

With `flag` enabled, window events have:

- `bpm`, `status`, `display_bpm`, and `display_status`: the display-policy outcome;
  conflicting candidates have a `null` BPM and `uncertain` status.
- `raw_bpm`, `raw_status`, and `raw_unavailable_reason`: the unchanged underlying
  selected-method result. Original supporting patches remain in `support`.
- `quality.method_agreement`: both method votes, their difference, the fixed
  tolerance, and the comparison status. These are diagnostics, not a probability
  that an estimate is correct.

Summaries distinguish `raw_estimated_windows`, display-eligible `estimated_windows`,
and `uncertain_windows`. These count finalized decisions, not actual screen
exposures; face loss or camera stalls may prevent a display-eligible value from
being shown. Batch-parity checks compare raw estimator results and selected
support, separately from this presentation policy.

Saved-sample replay restores its archived policy. Older archives without a policy
default to `off`, preserving their original window events. Enable the experiment
explicitly on a saved session:

```bash
pulsetrace replay-samples outputs/webcam-test-4/samples.jsonl \
  --agreement-policy flag --verify-batch --output outputs/webcam-test-4-agreement-flag
```

Archives created with `flag` record the tolerance and reject automatic policy
restoration if the installed tolerance later differs. Replay metadata preserves
both archived and current configurations. The experiment must be evaluated with
an independently timed reference before it can be claimed to improve accuracy;
rejection counts and reduced display availability must remain part of that evaluation.

The raw mean-color measurements allow full waveforms and spectra to be recomputed
later. Window logs contain spectral summaries rather than every PSD bin.
The archive records the acquisition configuration, dependency versions, and
source hashes of the processing modules. Standard JSON represents missing
numbers as `null`; explicit `Infinity` strings preserve nonfinite geometry
values without silently changing their gate behavior on replay.

Reprocess a saved session without opening the camera or loading the face model:

```bash
pulsetrace replay-samples outputs/webcam-test-4/samples.jsonl \
  --verify-batch --output outputs/webcam-test-4-replay
```

By default, replay uses the archived method, consensus, window policy, timestamps,
and reset boundaries. `--method green`, `--consensus zone`, and
`--window-policy full` allow explicit comparisons on identical samples. Results
retain rejection gaps; switching options does not imply an accuracy improvement.
The replay records the source archive's SHA256 and both archived and current
processing provenance. It refuses to overwrite the source session folder.
Normal replay reads measurements incrementally; `--verify-batch` explicitly
retains the session for the separate full-session check.

Older test folders without `samples.jsonl` cannot be reconstructed from their
summary logs. One more recording is needed to collect replayable measurements.

### Audit conflicting readings without changing the estimator

```bash
python scripts/audit_stream_session.py \
  --samples outputs/webcam-test-4/samples.jsonl \
  --events outputs/webcam-test-4/stream.jsonl \
  --output outputs/webcam-test-4-audit
```

This is an observational, full-session audit for older patch/comparison archives
with a single session and no resets. New larger-face archives without patch
measurements use `replay-samples --verify-batch` for measurement parity.
It first requires exact agreement between the original live windows and a
camera-free replay, and checks batch parity on the same samples. The output
contains `audit.json`, a window-summary CSV, full inspected spectra in CSV, and
plots for up to two windows with the largest disagreement between accepted POS
and green-channel votes. All session measurements and plots stay in ignored
local outputs; they are not repository examples or validation results.

The audit enumerates qualifying groups under the existing patch-voting rule,
including ties and shared patches. It also reports existing parent-region and
zone-voting outcomes on the same selected support. These are comparisons, not
automatic replacements or selected improvements. The signal bands, filters,
window selection, and thresholds remain unchanged.

Patch-area, brightness, and parent-region position spectra are inspected as
possible nuisance associations. A frequency shared by motion, brightness, and
color traces does not establish its physiological or artifact origin. Curves
are separately normalized for visual inspection and their heights cannot be
read as measurement confidence. The audit accepts no expected BPM or usual
range; determining which conflicting vote is correct needs an independent,
synchronized reference.

Each finalized window now includes a `quality` object, including when its BPM
is unavailable. The session configuration identifies this as
`quality_diagnostics_version: 1`. These observations do not change any gate,
threshold, selected interval, pulse estimate, or consensus decision.

- `quality.regions` reports raw motion, sampled-area-step, missing-sample, and
  optional photometric flag counts for the forehead and both cheeks. Missing
  samples can reflect an unusable sampling region as well as face-detection loss;
  the log does not claim to distinguish those causes.
- Buffered exclusion counts show the effect of the existing 0.5-second buffer.
  Raw counts cover events inside the nominal window; buffered counts can include
  an event just outside it. Causes overlap and must not be added together.
- Shared motion/loss in two parent regions excludes every region. A region can
  therefore be excluded with no raw flags of its own; the log names this cause.
- `longest_clean_interval` gives each region's longest uninterrupted clean span.
  `clean_pairs` and `longest_clean_pair` do the same for each pair of regions.
  Durations are last-sample time minus first-sample time, not frame-count/FPS.
- `clean_pair_requirement_met` reports whether a pair has at least the required
  ten clean seconds. This alone is not enough for `--window-policy full`, which
  requires clean support across the full window. The selected-policy usable
  regions and support endpoints are logged separately.
- Peak displacement, peak relative area change, and timestamp-gap counts help
  distinguish repeated small coverage disturbances from missing footage. An
  unavailable peak is `null`, never a fabricated zero or a non-JSON NaN value.

The latest finalized window's diagnostics are also included in the final summary
when that window is still retained as the current reading. `stream.jsonl` keeps
every finalized window's diagnostics even if face loss later clears the display.

For another diagnostic test, preserve the first run and use a new folder:

```bash
pulsetrace webcam --model models/face_landmarker.task --seconds 60 \
  --output outputs/webcam-test-4
```

Remain still with your face visible for the full 60 seconds for a signal-quality
check. The result logs and `samples.jsonl` can then be inspected locally. Earlier
logs without `quality` cannot retroactively identify the per-region rejection
cause; RGB samples and geometry were not saved in those files.

## Replay a recording before testing the camera

```bash
pulsetrace replay recording.mp4 --model models/face_landmarker.task \
  --verify-batch --output outputs/replay
```

Frames are decoded and consumed sequentially using their source timestamps.
Replay is unpaced: it checks the measurement path without claiming live-camera
throughput. `--verify-batch` explicitly retains all sampled measurements to audit
against full-session batch analysis using the same tracked samples. Normal
operation retains only a bounded rolling buffer. Reference labels never enter
the estimator or parity check.

A model-free synthetic check is also available:

```bash
pulsetrace demo --profile clean --seconds 26 --patches --output outputs/stream-fixture
pulsetrace replay outputs/stream-fixture/synthetic.avi --fixture-profile clean \
  --verify-batch --output outputs/stream-replay
python scripts/benchmark_streaming.py --output outputs/streaming-benchmark
```

`--fixture-profile` uses known rendered geometry and must only be used with the
matching controlled synthetic fixture. Those sessions are marked synthetic.
The fixed [benchmark protocol](../examples/streaming/protocol.json) covers a
steady pulse, a rising pulse, a motion burst, and face loss. Synthetic results
do not measure natural-video accuracy.

The [recorded synthetic check](../examples/streaming/benchmark.json) decoded
2,700 frames. All **22 finalized window decisions** matched batch analysis on
identical samples, including four unavailable motion/face-loss windows.
Eighteen windows produced estimates. Each recording's last nominal window was
left unfinalized because the remaining look-ahead was unavailable.

| Synthetic case | Estimated / finalized windows | Mean absolute difference from injected support-average rate |
|---|---:|---:|
| Steady 72 BPM | 4/4 | 0.0009 BPM |
| Rising 72–108 BPM | 6/6 | 0.0661 BPM |
| Motion burst | 4/6 | 0.0007 BPM |
| Face loss | 4/6 | 0.0007 BPM |

These use known rendered geometry and lossless video. No camera, MediaPipe
tracking accuracy, natural-video accuracy, or live throughput is established
by these numbers. Rejected windows remain in each denominator.

## Timing and result semantics

- Nominal windows are **12 seconds**. The webcam CLI updates every **2 seconds**
  by default (`--update-seconds 6` restores the legacy schedule). Video replay
  and direct engine/API calls retain the **6-second** default. Saved-sample replay
  restores its archived schedule unless `--update-seconds` overrides it.
- A window is finalized only after **0.5 seconds of motion look-ahead** arrives.
  The first reading therefore needs at least 12.5 seconds of source support
  after measurement starts, plus capture, tracking, queueing, and computation time.
  Webcam preparation precedes this support and is excluded from the sample archive.
- `available_at_s` is the earliest source-time deadline. `observed_at_s` records
  the consumed sample that made finalization possible. Webcam events also have
  `emitted_at_s` (result emission time, not a measured screen-presentation time)
  and `computation_seconds`.
- The estimate describes `analysis_start_s` through `analysis_end_s`. Continuous
  mode selects at least ten uninterrupted clean seconds inside the nominal window.
- Finalized readings are immutable. Rejected window events remain unavailable.
  Webcam `state` events can label a bounded previous value as `retained`; this
  does not add a measurement or increase estimated-window counts. Face loss clears the display immediately;
  a face returning cannot revive a reading cleared by face loss.
- Gaps over **0.25 seconds**, camera format changes, and buffer overruns reset
  the session. A new full warm-up follows; support is never joined across resets.
- A capture stall clears the displayed value even if no new sample arrives.
  End-of-file or stopping the camera does not flush an incomplete final window.

The rolling engine retains signal/geometry samples, not video frames. Its time
buffer includes pre-window motion context and a predecessor for area-step checks.
The default hard limit is 10,000 samples; exceeding it resets rather than silently
truncating the data needed by a window. Acquisition and tracking/sampling now run
on separate workers, independently of window analysis. The acquisition worker
reads continuously and hands over at most one pending frame. A newer frame
replaces an unsampled pending frame when tracking cannot keep up. Its original
read-completion timestamp is retained; the engine does not fabricate a nominal
frame interval. The sampling worker hands over at most 120 sampled measurements.
Sample-queue overflow drops the oldest sample and preserves timestamp gaps. The
preview retains only the latest processed frame and its matching landmarks.

Window events and the final summary include `capture_timing`: acquired and sampled
frame counts, frames replaced before sampling, sample-queue drops, camera-reported
FPS, observed read FPS, backend, latest frame shape, and mean/max queue wait,
tracking/sampling duration, and read-to-sample delay. Replaced frames are deliberate
skips and are distinct from losses after sampling. Missing camera metadata is
`null`. These are observed host timings, not verified sensor exposure timestamps
or guarantees of real-time performance. Replay excludes runtime capture telemetry
when checking raw measurements and finalized-window identity.

Earlier sessions serialized reads and sampling on one worker. The saved RGB
archives cannot reconstruct frames that were never read or sampled, and cannot
establish whether camera backend buffering affected exposure timing. This change
removes the direct read/tracking coupling; hardware behavior and any accuracy
effect still need a new acquisition and reference comparison.

Camera timestamps are monotonic frame-read completion times, not verified sensor
exposure timestamps. Camera backends may ignore the requested one-frame capture
buffer. Drops, pauses, and queue delay must be inspected on the target machine.

### Rough manual-count comparison

The preview now shows elapsed session time. If no separate pulse sensor is
available, a manual count can supply a rough interval-average comparison:

```bash
pulsetrace webcam --model models/face_landmarker.task --seconds 90 \
  --output outputs/webcam-test-5
```

Keep your face visible and still. Using your usual manual counting technique,
count beats from the preview's **00:10** to **01:10** and note the total. That is
a 60-second interval, so its beat count gives a coarse average BPM. Let capture
finish so the session and timing summary are saved. Note any missed count or
timing uncertainty rather than treating it as an exact reference.

A single manual count is not a synchronized beat-time reference and does not
validate each overlapping analysis window. The original estimates and abstentions
must be retained; the count must not be used to select a filter, frequency band,
sampling policy, or a preferred estimator after inspecting this recording.

## What remains before a public live application

Optional [tracking observations](TRACKING_OBSERVATIONS.md) compare image texture
movement with landmark motion during new camera sessions. Enable with
`--tracking-diagnostics`; observations are numeric and do not change pulse rules.

Optional [background-light recording and offline audit](LIGHTING_REFERENCE.md#record-a-paired-background-with-the-webcam)
is available with `--background-roi X Y WIDTH HEIGHT`. It records a visible fixed
rectangle's RGB averages beside the face samples, with explicit unavailable
states. It does not enable the experimental lighting screen in the live display.

The existing offline filter is applied to completed windows. This is not a
continuously causal pulse waveform. The existing quality rules are engineering
heuristics and the previously reported real-video outliers remain unresolved.

Tests cover streaming/batch parity, look-ahead events, incomplete tails, resets,
face-loss clearing, queue limits, and capture cleanup. Camera I/O is mocked in
automated tests; an actual camera session and synchronized contact-reference
evaluation are still required. See the [live-camera development notes](LIVE_CAMERA.md)
for the accuracy work and the later browser interface.
