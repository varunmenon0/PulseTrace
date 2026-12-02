# Spectral cutoff comparison

December 2, 2026. Implemented on `codex/rppg-recovery`, with no merge and the
default kept at 0.35. A lower cutoff is now an explicit setting for webcam,
video replay, and saved-sample replay.

The number is a spectral power fraction, not a calibrated probability that a
human pulse is correct. It measures power within ±0.15 Hz of the strongest peak,
relative to power inside 40–200 BPM. Face-tracking confidence, motion exclusion,
patch consensus, and POS/green disagreement are separate decisions.

## Research and fixed experiment

The [rPPG-Toolbox SNR calculation](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/evaluation/post_process.py)
uses the reference heart rate and its harmonics. That evaluation metric cannot
be copied into a camera confidence score without an independent reference.
PPG quality requirements also depend on the intended measurement; see the
[PPG quality study](https://www.frontiersin.org/journals/digital-health/articles/10.3389/fdgth.2020.619692/full).
Neither source establishes an optimal cutoff for PulseTrace.

Protocol `ef547a7` froze 0.35, 0.30 and 0.25 before predictions. The study holds
frames, RGB, filters, motion exclusions, selected support, consensus and reference
rules fixed. Flat signals and band-boundary peaks remain rejected at every
cutoff. Baseline values match the original public candidates, all 34 private
POS/green raw votes, and all 115 existing synthetic POS controls exactly.

| Cutoff | Public 12-patch, device-valid / 36 | MAE vs device BPM | Private POS votes / 34 | Latest POS / 8 |
|---|---:|---:|---:|---:|
| 0.35 | 28 | 3.958 BPM | 6 | 1 |
| 0.30 | 29 | 3.933 BPM | 2 | 0 |
| 0.25 | 27 | 3.739 BPM | 0 | 0 |

The three-parent comparator increases from 31 to 32 to 33 scorable device-label
windows. Its corresponding MAEs are 4.059, 3.969 and 3.899 BPM. For twelve patches,
the automatic contact-beat comparison has 23, 24 and 23 scorable windows out of
33 reference-valid nominal windows, with MAEs 1.779, 1.894 and 1.762 BPM.
Reference definitions and changing accepted sets must not be conflated with an
accuracy improvement. Private sessions have no synchronized per-window pulse
reference, so their vote counts cannot establish human accuracy.

Why can fewer readings result? A weaker patch enters the accepted-candidate pool
and changes the strict majority that must agree across regions. More individual
estimates need not yield a stable consensus. A lower threshold can also change
the BPM of a previously accepted consensus. The full report preserves every
candidate rather than treating availability as monotonic.

In the 88 pulse-present synthetic controls, correct raw POS candidates are
70, 71 and 71; wrong candidates are 12, 13 and 15. Among 27 no-pulse controls,
false candidates are 25, 25 and 26. Under the existing optional image/background
protection, correct readings remain 18 at each cutoff and false no-pulse
candidates are 13, 13 and 14. These generated controls are separate from natural
video results. Localized lighting remains unresolved.

## Try a modest reduction explicitly

This reprocesses the existing recording without opening a camera or changing
the original files:

```bash
.venv/bin/pulsetrace replay-samples outputs/webcam-tracking-1/samples.jsonl \
  --min-peak-fraction 0.30 --verify-batch --output outputs/confidence-30-replay
```

For a new optional camera test, choose a new output directory:

```bash
.venv/bin/pulsetrace webcam --model models/face_landmarker.task --seconds 60 \
  --min-peak-fraction 0.30 --output outputs/webcam-confidence-30
```

The selected nondefault cutoff is saved in the archive configuration. Replaying
it on this branch restores that value unless explicitly overridden. Older
archives without the setting retain their historical 0.35. Same-sample batch
verification uses the selected threshold. Existing method-disagreement and
motion rules remain active. Neither command supplies a human pulse reference.

Reproduce the complete paired comparison with:

```bash
.venv/bin/python scripts/compare_confidence.py
```

Output stays in ignored `outputs/confidence-study/summary.json`, including all
49 public windows, 34 private windows, 115 controls, raw candidates, reference
denominators, protocol and source hashes. The fresh cohort is untouched.

The modest reduction has a small public availability gain but worsens the saved
webcam sessions, so it is available as an experiment rather than enabled by
default. No threshold is chosen to reproduce an expected resting BPM.

Validation: 413 tests passed, one optional portrait-backed test skipped; source
and wheel builds passed. The 30% saved-session CLI replay passed its same-sample
batch check. Original 35% candidates matched all archived and public baselines.
