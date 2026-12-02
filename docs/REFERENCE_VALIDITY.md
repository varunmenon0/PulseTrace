# Contact-reference and withholding study

December 1, 2026, `codex/rppg-recovery`. This adds a contact-beat audit and an
optional protected estimation path. It does not change live defaults, replace
historical scores, or establish camera accuracy. Nothing is merged and the fresh
cohort remains unevaluated.

## Reference finding

Subject 24's 6–18 second window illustrates a difference between references:

| Measurement on matching selected support | BPM |
|---|---:|
| Reported sensor label median | 91.0 |
| Contact waveform spectral rate, earlier audit | 109.0 |
| Contact beats, time-weighted mean of 60/RR | 105.6 |
| Larger-face POS | 105.9 |
| Window-only EfficientPhys | 106.5 |

The rate increases during this interval. A spectral peak, interval mean, and
held/averaged device display need not agree. The beat value is computed from the
contact sensor alone: no camera BPM, expected resting rate, polarity selection,
or fitted lag enters the calculation. The old 15 BPM difference is insufficient
evidence of a 15 BPM camera error. This does not establish a particular sensor
delay or independently verify clock alignment.

The [official UBFC description](https://sites.google.com/view/ybenezeth/ubfcrppg)
provides both waveform and reported heart rates; the
[Toolbox loader](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/dataset/data_loader/UBFCrPPGLoader.py)
uses the waveform. The [CleanerPPG paper](https://doi.org/10.3390/app10238630)
explains how noisy references and automatic peak detection can bias evaluation.
Its human-reviewed annotations have not been obtained here. Automatic beats
are never labelled as reviewed ground truth.

Subject 20 has 1,030 device-label samples outside 40–200 BPM; subject 24 has 331.
Reference and video sample counts match, but indexed timestamp differences reach
about 0.97 seconds. Matching counts alone do not prove a clock mapping. The audit
retains original clocks and zero offset; it never aligns labels to predictions.

## Automatic contact reference

The protocol was frozen in `c4d0b10`, detector-source hashes in `82af1a8`, and
image fixtures in `ef2a298` before the new evaluations. These are development
results on previously inspected recordings, not a new holdout.

`pulsetrace.contact_reference` splits at gaps above 0.25 seconds, interpolates
within segments to 60 Hz, applies a second-order 0.5–8 Hz zero-phase filter, and
detects Elgendi systolic peaks. Interpolation adds no original timing precision.
Detector conventions match pinned
[NeuroKit2 v0.2.12](https://github.com/neuropsychology/NeuroKit/blob/c6b8e938017f030667ea79e8bc9b5b6dd3925882/neurokit2/ppg/ppg_findpeaks.py)
exactly on four synthetic rates and all seven usable natural contact segments.
Flat signals safely return no beats. The upstream MIT notice is preserved in
`licenses/NeuroKit-MIT.txt` and the package build.

The reference requires beats bracketing both edges in one segment, one-second
filter-edge exclusion, six overlapping intervals, RR rates within 40–200 BPM,
and contact beat/spectral rates within 5 BPM. It averages 60/RR over time,
including partial intervals. Nominal reference eligibility is computed for every
window independently of camera availability; errors then use actual camera
waveform support.

All five planned recordings and all 49 nominal windows remain in the report.
There are **33 automatic-reference-valid windows**, distributed 8, 8, 7, 5, 5
across subjects 20, 22, 23, 24, 25. Seven windows lack beat bracketing; nine cross
reference gaps or uncovered edges. This differs from the historical 36
device-label-valid windows and earlier 30-window spectral audit.

| Candidate with original filtering | Scorable / 33 | MAE vs automatic beats | Maximum difference |
|---|---:|---:|---:|
| Larger-face POS | 33 | 1.796 BPM | 4.867 BPM |
| Window-only EfficientPhys | 33 | 1.793 BPM | 4.838 BPM |

On 24 common windows with both references, POS MAE is 3.907 BPM against device
labels and 1.783 against automatic beats. EfficientPhys gives 3.829 and 1.787 BPM.
This reference-method comparison does not replace headline accuracy scores.
All original device-label results and failed promotion gates are preserved.

## Protected estimation path

`pulsetrace.validity.guarded_estimate` takes completed, paired 30 Hz raw crops,
skin RGB, background RGB, and explicit original quality eligibility. It:

1. Returns unavailable on original quality exclusions, including missing faces.
2. Blocks identical raw frames before normalization or neural inference.
3. Fits a per-frame/channel gain and offset to the first raw crop. If global
   transforms explain at least 95% of temporal pixel energy, it withholds the
   input as global-color ambiguity. This is not a lighting diagnosis.
4. Withholds missing background and applies the existing independent-background
   overlap screen: ±0.15 Hz and 35% channel band power. It never replaces or
   adjusts a frequency, switches methods, or reuses a stale estimate.

The background approach is motivated by
[Li et al., CVPR 2014](https://openaccess.thecvf.com/content_cvpr_2014/papers/Li_Remote_Heart_Rate_2014_CVPR_paper.pdf).
This screen does not reproduce that paper's adaptive rectification algorithm.
Different lighting on face/background, moving objects, and contaminated
references remain limitations. See the [earlier study](LIGHTING_REFERENCE.md).

Public backgrounds were measured from the same five verified videos with a
fixed predeclared rectangle and actual face tracking to reject geometric overlap.
Decoded timestamps match the saved face frames exactly. That pass saves RGB
averages, not full images. Both candidates retain every public estimate under
the guards; no scorable public estimate is lost. This does not establish
rejection of natural challenging lighting.

## Quantized synthetic controls

The frozen suite has 115 shared image/RGB cases: 88 pulse-present and 27
pulse-absent. These are generated controls using a public face crop, separate
from natural video and human pulse validation.

| Measurement | Larger-face POS | EfficientPhys |
|---|---:|---:|
| Correct pulse-present candidates, raw | 70 / 88 | 75 / 88 |
| Correct pulse-present candidates, protected | 18 / 88 | 18 / 88 |
| Wrong pulse-present candidates, raw → protected | 12 → 0 | 13 → 0 |
| False no-pulse candidates, raw → protected | 25 → 13 | 27 → 14 |
| Correct candidates withheld | 52 | 57 |

All twelve global-flicker controls are rejected. The neural static-image false
candidate is blocked. Both methods retain all eight pulse-only fixtures
correctly. An explicit positive integration check reproduces the paired model
candidate through the protected inference API.

However, all twelve localized-light controls survive. One POS and two model
noise-only controls survive. A deliberately identical-input pair labelled as
pulse versus localized illumination receives identical decisions: RGB cannot
distinguish two causes that produce the same pixels. This failing counterexample
is preserved explicitly, not counted as a successful lighting test.

Genuine injected pulses are also lost when light dominates, pulse and light
frequencies coincide, backgrounds contain pulse, or references are missing.
Total abstention on missing references is not successful artifact detection.
Low error on retained pulse-present fixtures must be read alongside coverage
loss and accepted pulse-absent controls.

## Reproduce

Run from the repository root after the [recovery setup](RECOVERY_RESULTS.md).
These commands do not open a camera or download the fresh cohort:

```bash
.venv/bin/python scripts/verify_contact_detector.py --download
.venv/bin/python scripts/evaluate_validity.py
outputs/neural-runtime/bin/python scripts/benchmark_validity_controls.py --neural
.venv/bin/python scripts/plot_reference_check.py
.venv/bin/python -m pytest -q
```

The parity command fetches only missing checksum-pinned source snapshots.
Natural evaluation reuses background caches or measures the five existing
public videos. It requires the complete original cohort and verifies video/model
hashes, timestamps, and original matched frame indices. It writes
`outputs/reference-validity/summary.json` and verifies that the original
`outputs/recovery-benchmark/summary.json` is unchanged. Synthetic reports go to
`outputs/validity-controls/summary.json`; omit `--neural` to run POS without
PyTorch. The reference plot is written as PNG and PDF. Generated reports, data,
assets, and caches remain uncommitted.

Reports retain every denominator, abstention, raw/protected decision, common
window error, false control, and source hash. The natural report also retains
original device-label results. Frozen specifications are in
`examples/extraction-experiments/validity-*.json`.

Validation: **400 tests passed, 1 optional portrait-backed test skipped**.
Source and wheel builds passed, including the NeuroKit license notice. Repeated
runs matched all 49 public window records and all 115 image-control cases
exactly. The original recovery report retained SHA256
`9ee18cf9b26ca584d3912c8d715a4b533bfd2fc8d91e35f6f506c8e70cc873f0`.

## Decision

The beat audit supplies a better-defined supplemental target and explains a
major reference discrepancy. Static/global-color withholding is implemented and
tested. The combined policy still fails localized-light and noise controls and
loses too many synthetic pulse-present readings. It is not promoted to the webcam
display. Reviewed beat labels and independently established clock provenance
remain necessary before accuracy claims or fresh holdout evaluation. No
threshold or historical gate was relaxed to declare success.
