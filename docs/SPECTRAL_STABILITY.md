# Short-window spectral stability study

The fixed comparison on `codex/rppg-recovery` tests whether spectrum averaging
improves the larger-face estimator without relaxing its gates. **Neither variant
is promoted to live use.** Webcam and replay defaults remain unchanged, and
nothing is merged.

## Finding and fixed methods

In all seven quality-eligible windows of the latest development camera archive,
the original Welch call contains only one periodogram after the one-second edge
trim. Its segment spans roughly 9.6–10.0 seconds. There is no averaging across
multiple segments in those calls. This is a plausible variance limitation, not
proof that it caused a particular pulse error.

[SciPy's Welch documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html)
describes overlapping-segment averaging. Its
[DPSS documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.windows.dpss.html)
describes tapers used for multitaper spectra. The experiment freezes three choices:

| Spectrum | Processing after the unchanged waveform filter and edge trim |
|---|---|
| `baseline` | Existing Welch calculation, up to ten seconds per segment |
| `welch_two` | Two Hann segments of length floor(2N/3), overlapping so both ends of the same central waveform are covered |
| `dpss_three` | Three density periodograms, equally averaged; periodic DPSS with NW=2, K=3, norm=2 |

The [protocol](../examples/extraction-experiments/spectral-stability-protocol.json)
was committed as `bf154cd` before implementing or evaluating the variants.
No parameter is chosen from closeness to a user's reported resting heart rate.

Every choice receives the same resampled RGB, POS or green source, linear detrend,
fourth-order zero-phase 40–200 BPM filter, one-second edge trim and analysis
support. The cutoff stays 0.35, peak neighborhood ±0.15 Hz and disagreement
tolerance five BPM. POS remains the selected source; green can flag disagreement
but never replaces it. Missing green does not itself reject POS, matching the
existing display policy.

Only spectral weighting and averaging change. Window bandwidth, peak shape and
frequency-grid spacing differ, so concentration values are not interchangeable
calibrated confidence scores. The shorter Welch segments trade resolution for
averaging; DPSS smoothing broadens peaks. Four-times FFT padding does not add
physical frequency resolution. No cutoff is retuned to compensate.

## Synthetic stress results

The predeclared grid contains 720 pulse-present RGB cases and 60 separate
pulse-absent controls. Pulse rates are 48, 84, 126 and 174 BPM; the grid spans
three base colors, three pulse directions, two frame rates, five profiles and
two fixed noise seeds. Profiles include clean, common light, colored light,
two lights and low SNR. All cases have the fixed timing jitter/drop pattern.

These reuse known synthetic families with new seeds, at twelve seconds to match
the live window. They are development stress tests, not a new population holdout,
skin-tone model, natural-video validation or full tracking benchmark. RGB cases
sharing a relative color family are dependent.

| Spectrum | Displayed / 720 | Correct within 5 BPM | Wrong by >5 BPM | Abstained | Displayed-set MAE |
|---|---:|---:|---:|---:|---:|
| Baseline | 336 | 300 | 36 | 384 | 6.330 BPM |
| Two-segment Welch | 336 | 300 | 36 | 384 | 6.279 BPM |
| Three DPSS tapers | 228 | 165 | 63 | 492 | 10.409 BPM |

The common displayed set has 219 cases: MAE is 8.170, 8.157 and 8.860 BPM,
respectively. Returned-set error alone must not be interpreted as all-case error.
Abstentions are not scored as zero error. In clean cases, baseline and Welch
each display all 144 correctly; DPSS displays 102, including six wrong by >5 BPM.
On low-SNR cases, both baseline and Welch display 117/144 correctly; DPSS displays
51, of which fifteen are wrong by >5 BPM.

For pulse-absent controls, baseline and Welch each display 12/60 false candidates;
DPSS displays 9/60. All such displays occur in colored-light controls. Both POS
and green can follow the same imposed lighting frequency, so agreement does not
establish a human pulse. Flat, noise-only and common-light controls produce no
POS candidates in this fixed suite. Two-light controls produce twelve POS
candidates per spectrum but no displays because of disagreement. Full per-method
and per-profile results, including withheld candidates, remain in the report.

## Saved natural sessions

All three predeclared development archives are included, with eight finalized
windows each. Larger-face baseline diagnostics reproduce every original window
exactly. Batch parity passes for all 24 windows. Original selected clean support,
parent-region eligibility, motion exclusions, lookahead, reset boundaries and
missing-sample abstentions apply identically to all spectra.

Each cell lists **displayed / uncertain / unavailable**:

| Development session | Baseline | Two-segment Welch | Three DPSS tapers |
|---|---:|---:|---:|
| Earlier 1080p capture | 4 / 1 / 3 | 5 / 1 / 2 | 4 / 1 / 3 |
| Earlier 640×480 capture | 4 / 3 / 1 | 5 / 2 / 1 | 5 / 1 / 2 |
| Latest 640×480 main-mode capture | 4 / 1 / 3 | 4 / 1 / 3 | 6 / 0 / 2 |

The latest session's original quality-excluded window remains unavailable under
every spectrum. A new estimator cannot recover absent clean support. The Welch
variant gains one displayed window in each older session but none in the latest.
DPSS's higher natural availability is insufficient evidence of improvement given
its worse synthetic pulse-present results. All windows remain in the denominator;
none is selected using a manual average. Natural archives have no synchronized
independent reference, so no per-window accuracy is scored. Overlapping windows
are not independent measurements. The fresh public cohort remains untouched.

## Implementation and reproduction

`signal.analyze` has a private research spectrum callback. Its ordinary path is
unchanged; live commands cannot select the experimental spectra. Callback output
must have finite, nonnegative power and ordered frequencies covering the heart
rate band. `spectral_stability` implements the fixed adapters. Tests compare the
two-segment output against independent endpoint periodograms, DPSS against an
explicit FFT density calculation, baseline arrays exactly, waveform support,
flat/invalid inputs, motion abstention and archive replay.

```bash
.venv/bin/python scripts/compare_spectral_stability.py \
  --samples outputs/webcam-face-skin-1/samples.jsonl \
  --samples outputs/webcam-face-skin-640-1/samples.jsonl \
  --samples outputs/webcam-face-primary-640-1/samples.jsonl \
  --output outputs/spectral-stability
```

Omit `--samples` for synthetic controls alone. Outputs include `synthetic.json`,
one report per private archive and `summary.json`. They retain the protocol,
input and implementation hashes, package versions, all abstentions, per-method
candidates, display decisions and segment/taper counts. Original recordings
stay untouched. Outputs and private RGB/geometry archives are never committed.

Validation: 467 tests passed, one optional portrait-backed test skipped, and
source/wheel builds passed. The 24 original larger-face diagnostic windows
matched exactly before each natural comparison.

## Decision

Keep the existing live pipeline and thresholds. Two-segment Welch offers a small
development-session availability change without fixing the latest session;
three-taper smoothing trades availability for unacceptable errors on these
synthetic controls. Neither resolves lighting ambiguity. More smoothing alone
is not established as a fix by this study.

The next useful acquisition experiment should record an independent background
light trace and tracking diagnostics alongside the larger-face signal, using the
existing recording flags. Those measurements can help test lighting and mask
changes; RGB means alone cannot reconstruct unrecorded spatial detail or prove
the cause of a rejected window. A synchronized pulse reference is still needed
to evaluate accuracy. The existing [lighting study](LIGHTING_REFERENCE.md) and
[validity study](REFERENCE_VALIDITY.md) document limits of using background signals
as a veto; this study adds no such live veto or missing-reference requirement.

For that next recording, keep the small top-left background box on a stationary
background, away from your face and any screen. Use a new output folder:

```bash
.venv/bin/pulsetrace webcam --model models/face_landmarker.task --seconds 60 \
  --primary-source face-skin --capture-size 640 480 \
  --tracking-diagnostics --background-roi 0.02 0.02 0.12 0.12 \
  --output outputs/webcam-noise-diagnostic-1
```

The background and optical-flow observations are recording-only diagnostics;
they do not change pulse decisions. The box is rejected if it overlaps the face.
No camera images are saved. The extra tracking work can affect sampling speed,
so the next audit must also check the existing capture timing counters.
