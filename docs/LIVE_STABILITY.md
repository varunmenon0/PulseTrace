# Experimental live stability checks

Research and protocol fixed December 3, 2026, before testing this policy on the
saved sessions. This is an optional presentation guard on `codex/rppg-recovery`.
It does not replace the pulse estimator or establish accuracy on a person.

## What other pipelines do

| Primary source inspected | Relevant implementation or finding | Decision for PulseTrace |
|---|---|---|
| [pyVHR](https://pmc.ncbi.nlm.nih.gov/articles/PMC9044207/), [temporal helper](https://github.com/phuselab/pyVHR/blob/a6270f04a97f05a13d145dd0a5e8c8df48d8bd62/pyVHR/extraction/utils.py) | `adjust_BMPs` uses a median/MAD neighborhood including future windows; it may select another cluster or replace the value with the median. Patch medians in `BPM_median` are a separate, within-window operation. | Borrow robust deviation detection, using past windows only. Preserve the raw candidate and withhold the display instead of replacing it. |
| [Adaptive correction, Tian et al., 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13000236/), [author code](https://github.com/shuoli-roy/rppg_adaptive_correction/tree/bbe2cccb0cd8bf6b94cb1b9863ab520c235564b8/filters) | The paper describes an adaptation stage and sustained directional evidence. It reports failures of simple outlier rejection during exercise and sensitivity to a bad starting value. `IndexFilter` confirms directional changes; `OutlierFilter` substitutes the previous value; its Kalman comparator starts at a fixed 75 BPM. | Confirm persistent changes, allow upward and downward recovery symmetrically, and explicitly initialize. Do not import fixed starting rates, physiological rate limits, integer quantization, or previous-value substitution. This is an independent adaptation, not a reproduction of its algorithm or reported performance. |
| [AMTC, Zhu et al.](https://arxiv.org/abs/2005.06686), [author project](https://zhuqiangumd.github.io/research/2018-AMTC) | Dynamic programming follows multiple energy traces; online and offline timing differ. A dominant trace can be an interferer. | A possible later spectral-candidate experiment. It changes candidate selection and delay, so it is not silently added to a confidence flag. A smooth trace alone cannot validate a heartbeat. |
| [Dedicated exposure control, Laurie et al., 2020](https://doi.org/10.1109/ACCESS.2020.3003548) | Controls exposure using ROI intensity statistics and saturation modeling rather than a generic aesthetic brightness target. | Observe photometric instability separately from geometry. Mean RGB archives cannot reconstruct pixel saturation or camera settings, so this implementation does not claim exposure control or saturation detection. |
| [Exposure study, Odinaev et al., CVPRW 2023](https://www.ieda.ust.hk/dfaculty/so/pdf/Odinaev-et-al-CVPRW2023.pdf) | Studies gain, exposure time, brightness and signal quality on two cameras. Optimal settings depend on task and hardware. | Do not copy a universal skin-brightness interval or assume a successful OpenCV setter proves exposure is locked. Use relative changes plus an explicit engineering check for means close to the digital rails. |
| [pyVHR pixel extraction](https://github.com/phuselab/pyVHR/blob/a6270f04a97f05a13d145dd0a5e8c8df48d8bd62/pyVHR/extraction/sig_extraction_methods.py) | Rejects a pixel when all three channels are low or all are high; defaults and pipeline overrides differ. This acts before averaging. | Do not confuse per-pixel masking with an ROI-mean test, or apply those thresholds retroactively to saved averages. |
| [Dynamic illumination, Hansen et al., CVPRW 2023](https://openaccess.thecvf.com/content/CVPR2023W/CVPM/papers/Hansen_Real-Time_Estimation_of_Heart_Rate_in_Situations_Characterized_by_Dynamic_CVPRW_2023_paper.pdf) | Uses multiple facial ROIs and a trained network; its in-house capture uses fixed exposure and white balance. | Useful evidence for acquisition and training design, not a drop-in filter or a validated checkpoint for this camera. Keep the current matched-frame POS/green comparison. |
| [Bounded Kalman filter, Prakash and Tucker, 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5854085/) | The bounded Kalman filter stabilizes image-feature tracking. It is not simply a scalar BPM smoother. | Existing geometric checks pass the latest windows; adding a tracker does not directly address the observed color ramp. |

Pinned source-file URLs and Git blob hashes are in
`examples/live-stability/sources.json`. No upstream source, recordings, or model
weights are vendored. Earlier POS/CHROM/filter studies remain in
[PIPELINE_REVIEW.md](PIPELINE_REVIEW.md) and [SPECTRAL_STABILITY.md](SPECTRAL_STABILITY.md).

## Fixed policy, version 1

`--stability-policy flag` requires `--primary-source face-skin`. Default `off`
preserves the earlier estimator and presentation behavior exactly. All settings
are engineering heuristics, not calibrated confidence or physiological limits.
No expected or manually measured BPM enters the policy.

1. Observe larger-face RGB before filtering, causally. Complete 0.5-second bins
   supply medians. Require four completed bins (2 seconds); compare their channel
   range, including the current RGB, relative to the channel median. A change
   exceeding 5% in any channel is unstable. Means with luminance at or below 5,
   or at or above 250 on the 8-bit scale, interrupt initialization. These extreme
   mean checks do not measure clipped-pixel fractions or classify skin tone.
2. Flag a window if any of its original selected raw support was unstable, or
   if a photometric interruption occurred between that support and emission.
   Missing face samples, timestamp gaps and camera resets clear history. A live
   instability clears the previous display immediately, without waiting for the
   next completed window. No RGB, motion mask, sample interval, spectrum, or raw
   candidate changes.
3. Initialize temporal history from two eligible, mutually non-overlapping
   windows within 10 BPM. Eligibility retains the existing spectral and selected
   method-agreement rules. Overlapping windows cannot confirm each other.
4. Compare each current candidate to the median of up to five earlier evidence
   windows: flag deviations above `max(10 BPM, 3 * 1.4826 * MAD)`. Add history at
   most once per 12 seconds. Prune history older than 60 seconds; reinitialize
   after 24 seconds without an eligible candidate. Current and future values do
   not enter their own comparison baseline.
5. A deviation is not permanently rejected: two consecutive eligible candidates
   on the same side of history, with non-overlapping support, reestablish history
   at the new level. Intervening unavailable/disagreeing windows interrupt this
   confirmation. This also permits ramps; it does not assert that any persistent
   signal is a pulse. No old estimate is displayed in place of a withheld one.

Window diagnostics retain the history median/MAD, threshold, evidence timing,
image status and reasons. They are qualitative flags, not a confidence percent.
The first displayed estimate is deliberately delayed, typically until about
31 seconds in a steady 60-second recording. Long or rapid changes can cause
additional withholding and initialization delay. Stable periodic lighting can
pass all checks; steady low-SNR signals can still produce false candidates.

## Evaluation fixed before predictions

`examples/live-stability/protocol.json` fixes the settings and synthetic cases.
Compare policy off/flag on identical frames, filters, support and raw candidates.
Keep all windows, including withheld/unavailable ones, in denominators. Score
synthetic signals separately: constant rates spanning the analysis band, ramps,
steps, transient wrong candidates, startup color ramps, lighting changes,
near-rail means, gaps, and pulse-absent controls. Report acquisition/reacquisition
delay and lost correct candidates as well as false displays.
The pulse-absent controls include flat RGB and a pulse-like periodic lighting
driver; the latter deliberately has the same RGB as the clean fixture. This
checks the fundamental source ambiguity rather than inventing discrimination.

Replay all three latest off/on/off recordings and earlier larger-face archives
as development data. Preserve every raw measurement and report availability and
flag reasons. Manual session-average readings are contextual only, not aligned
window truth; do not compute human MAE from them or choose settings to approach
60 BPM. The fresh public cohort remains untouched. Independent synchronized
pulse measurements are still needed to establish natural-video accuracy.

## Measured development results

The fixed design was committed as `ea696ed`; the implementation, including the
explicit periodic-lighting negative control, as `d64249b` before evaluation.
All 56 saved-video windows and 288 generated RGB windows retain exactly the same
raw candidates, spectra, quality exclusions and selected intervals under off
and flag. Seven eligible natural archives also passed the independent
same-sample batch check and chronological replay of the presentation flags. One
listed older archive lacks larger-face RGB and is explicitly ineligible.

| Saved development session | All windows | Off: displayed | Flag: displayed |
|---|---:|---:|---:|
| Latest A1, light off | 8 | 6 | 3 |
| Latest B, light on | 8 | 6 | 3 |
| Latest A2, light off | 8 | 6 | 1 |
| Four earlier larger-face recordings combined | 32 | 20 | 8 |
| Total | 56 | 38 | 15 |

The 84.056 BPM first candidate in A2 is withheld for unstable image support,
not because it differs from an expected heart rate. Its POS and green votes are
still recorded. The latest three sessions' first displays occur at approximately
39.5, 43.5 and 55.5 seconds. Startup and interrupted initialization cause most
additional withholding; no latest-session window reaches the established-history
deviation state. Thus these recordings exercise initialization, not a successful
demonstration of temporal spike rejection on a person.

As a diagnostic counterfactual, applying only the image check to the existing
display decisions would retain 16/24 latest and 34/56 total windows. The combined
policy retains 7/24 and 15/56 respectively. This separates the small startup
effect from the much larger temporal-initialization cost. It is not a separately
selectable or validated live mode. No natural-video error score is computed.

| Generated RGB control, four rates per case | Windows | Off: displayed | Flag: displayed |
|---|---:|---:|---:|
| Constant pulse | 32 | 32 | 20 |
| Four-second startup color ramp | 32 | 32 | 20 |
| Lighting step at 24 seconds | 32 | 31 | 4 |
| Mean near low digital rail | 32 | 32 | 0 |
| Mean near high digital rail | 32 | 32 | 0 |
| Flat, pulse absent | 32 | 0 | 0 |
| Periodic lighting only, pulse absent | 32 | 32 | 20 |
| Genuine rate ramp | 32 | 32 | 10 |
| Genuine rate step | 32 | 31 | 11 |

These are synthetic mean-color fixtures with known geometry, not physical camera
tests. All scorable displayed candidates under both policies are within 5 BPM of
their injected fixture reference. For steps, four mixed-rate transition windows
have no stationary reference and remain in coverage counts: off has 28 scorable
displays, flag has eight. Near-rail fixtures deliberately preserve a mathematically
recoverable clean pulse; their rejection demonstrates a cost of the quality
heuristic, not evidence that these synthetic estimates were wrong.

Constant cases first display at 30.5 seconds. The illumination step delays the
next display until 54.5 seconds. Rapid 48→174 and 174→48 BPM ramps over 60 seconds
never initialize, while 84→126 and 126→84 ramps each retain 5/8 windows. This is a
serious limitation of requiring a compact initial history. In separate candidate
sequence controls, an isolated spike is flagged, sustained increases/decreases
reacquire after 12 seconds of confirming evidence, and a bad initial candidate
does not permanently anchor the history. Those sequence tests start from supplied
synthetic candidates; they are not end-to-end human accuracy results.

The periodic-lighting control still produces 20 false displays out of 32, exactly
matching clean-signal availability. Temporal smoothness does not resolve source
ambiguity. Broad history dispersion can also weaken later deviation flags. These
results do not justify enabling this policy by default or claiming improved
accuracy. A less costly initialization policy would require a new frozen
experiment and a synchronized independent pulse reference, rather than selecting
settings to match these personal sessions.

Aggregate results are in `examples/live-stability/results.json`. Full local window
diagnostics remain in ignored `outputs/live-stability-natural/summary.json` and
`outputs/live-stability-synthetic/summary.json`. Recordings and RGB traces are not
published.

## Try the optional mode

Run from the repository root on `codex/rppg-recovery`, with the existing Python
environment and verified face model. Use a fresh output folder:

```bash
.venv/bin/pulsetrace webcam --model models/face_landmarker.task \
  --primary-source face-skin --stability-policy flag --seconds 90 \
  --output outputs/webcam-stability-1
```

Keep your face, camera and screen brightness fixed in steady diffuse light.
Allow at least 30 seconds for initial history; weak or interrupted windows can
delay a reading much longer. Press Q or Esc to stop. The preview clears rather
than showing an old BPM during a flagged window. `raw_bpm` and all flag reasons
remain in `stream.jsonl`; a dash is not a measured heart rate of zero. This
command saves numeric RGB/geometry measurements, not camera video.

Test on existing measurements without opening the camera:

```bash
.venv/bin/pulsetrace replay-samples outputs/lighting-comparison-2/a2/samples.jsonl \
  --stability-policy flag --verify-batch --output outputs/stability-a2-replay
```

New archives restore the policy and exact version/settings automatically. Use
`--stability-policy off` to compare the original behavior on the same saved
samples. Old archives without a stability setting retain off. A changed saved
policy configuration requires an explicit override rather than silent reuse.

Reproduce the fixed comparisons without camera access:

```bash
.venv/bin/python scripts/evaluate_live_stability.py
```

`--synthetic-only` and `--natural-only` select subsets. Missing or ineligible
private archives are explicitly reported, never replaced with generated inputs.

Validation: editable installation succeeded; 519 tests passed and the optional
model-backed integration test was skipped. Source and wheel builds passed,
including explicit checks for the shipped policy module and source-package
protocol/research/results. The command-line A2 replay passed raw batch parity
and chronological flag replay. No camera was opened during these checks.
