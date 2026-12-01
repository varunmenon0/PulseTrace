# Comparison with published rPPG pipelines

Reviewed November 30, 2026, against PulseTrace commit `604920f`. This is a
source-code review, not an execution of the upstream packages or an accuracy
benchmark. Versions and file hashes are pinned in the
[source manifest](../examples/extraction-experiments/upstream-sources.json).
Current repository defaults can differ from a paper's evaluation settings.

## Why these references

- **rPPG-Toolbox:** published in the NeurIPS 2023 Datasets and Benchmarks track,
  with classical and learned methods and dataset evaluation infrastructure.
  [Publication](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d7d0d548a6317407e02230f15ce75817-Abstract-Datasets_and_Benchmarks.html).
- **pyVHR:** a peer-reviewed Python framework explicitly organized around
  extraction, preprocessing, BVP estimation, aggregation, and dataset assessment.
  [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9044207/).
- **iPhys:** McDuff and Blackford's published MATLAB reference toolbox, useful
  for independently checking classical method structure and ECG/PPG evaluation.
  [Authors' publication page](https://www.microsoft.com/en-us/research/publication/iphys-an-open-non-contact-imaging-based-physiological-measurement-toolbox/).

Publication and public implementation make these useful comparators. They do
not establish that any selected settings will work on a particular webcam.

## Implementation differences

| Stage | PulseTrace live branch | rPPG-Toolbox | pyVHR |
|---|---|---|---|
| Face support | MediaPipe each sampled frame; three parent polygons split into 12 fractional patches; ambiguous/missing faces rejected | Configurable face crop/resize; fixed first-frame, periodically updated, or median boxes | MediaPipe-based holistic or landmark patch extraction; convex-hull or learned face-parsing skin extraction |
| POS source | 1.6 s, rounded sample count; standard color projection and variance ratio; overlap **averaging** | 1.6 s, ceiling sample count; same projection and ratio; overlap **addition** | 1.6 s, integer-truncated sample count; same projection and ratio; overlap **addition** |
| Post-POS processing | Linear detrend; fourth-order zero-phase 40–200 BPM filter | Smoothness-prior detrend, lambda 100; first-order zero-phase 0.75–3 Hz filter in the POS function | Filtering is separately configured; reviewed single-video path enables sixth-order zero-phase 0.65–4 Hz post-filtering by default |
| CHROM | Research-only `chrom_window`: mean-normalized whole-window axes, band-limited coefficient; shared PulseTrace final filter | Short 1.6 s windows, even sample count, 50% overlap, third-order 0.7–2.5 Hz axis filtering, Hann overlap-add | Reviewed `cpu_CHROM` computes whole-input axes and a variance ratio; preprocessing/post-filtering live outside that function |
| Rate extraction | One-second edge trim; Welch segments up to 10 s; fourfold FFT padding; local log-peak interpolation | Evaluation path uses padded periodogram peak or peak detection; its filter/search defaults differ from the POS function | Welch with up to 256 samples per segment, 2048-point FFT by default; spectral peak estimation |
| Patch aggregation | Unique strict majority of eligible candidates within 5 BPM, across at least two parents; parent-balanced median | Reviewed classical path averages its video ROI before extracting one waveform | Patch medians/MAD or motion-aware PSD clustering are available |
| Abstention | Rejects diffuse/flat/boundary signals, quality failures, tied votes; live policy flags POS/green conflicts | Reviewed evaluation helper chooses a spectral peak; it has no equivalent PulseTrace 35% concentration gate | Reviewed median/clustering routes use different rules from our strict cross-parent vote |
| Timing | Original sampled timestamps, gap-aware resampling, completed 12 s windows every 6 s, 0.5 s look-ahead | Reviewed classical/evaluation path uses supplied fixed sampling rate and configurable video/evaluation chunks | Reviewed single-video path uses video FPS, configurable window duration, and 1 s stride |

Pinned source references for the table:

- Toolbox [POS](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/unsupervised_methods/methods/POS_WANG.py),
  [detrending](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/unsupervised_methods/utils.py),
  [CHROM](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/unsupervised_methods/methods/CHROME_DEHAAN.py),
  [face preprocessing](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/dataset/data_loader/BaseLoader.py),
  [evaluation](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/evaluation/post_process.py),
  [evaluation windowing](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/unsupervised_methods/unsupervised_predictor.py).
- pyVHR [methods](https://github.com/phuselab/pyVHR/blob/a6270f04a97f05a13d145dd0a5e8c8df48d8bd62/pyVHR/BVP/methods.py),
  [single-video pipeline](https://github.com/phuselab/pyVHR/blob/a6270f04a97f05a13d145dd0a5e8c8df48d8bd62/pyVHR/analysis/pipeline.py),
  [skin extraction](https://github.com/phuselab/pyVHR/blob/a6270f04a97f05a13d145dd0a5e8c8df48d8bd62/pyVHR/extraction/skin_extraction_methods.py),
  [filtering](https://github.com/phuselab/pyVHR/blob/a6270f04a97f05a13d145dd0a5e8c8df48d8bd62/pyVHR/BVP/filters.py),
  [BPM aggregation](https://github.com/phuselab/pyVHR/blob/a6270f04a97f05a13d145dd0a5e8c8df48d8bd62/pyVHR/BPM/BPM.py),
  [Welch configuration](https://github.com/phuselab/pyVHR/blob/a6270f04a97f05a13d145dd0a5e8c8df48d8bd62/pyVHR/BPM/utils.py).

The Toolbox evaluation helper currently searches 0.6–3.3 Hz by default and
explicitly recommends 0.75–2.5 Hz for closer reproduction of its NeurIPS results.
That distinction prevents treating a repository's current defaults as the
published experimental configuration.

iPhys independently confirms the short-window POS overlap-add structure and
short-window Hann-overlap CHROM structure. Its inspected scripts average the
supplied video ROI; face detection/tracking is a placeholder, and optional skin
segmentation is off. It is therefore not an interchangeable webcam front end.
The POS script computes ECG rate from reference peak intervals and optionally
does the same for PPG; SNR also uses the ECG reference. Those reference-dependent
evaluation quantities cannot become live confidence measures without a sensor.
[POS source](https://github.com/danmcduff/iphys-toolbox/blob/65deeb46aea80c04009fe304a6612e4ef1497f08/POS_WANG.m),
[CHROM source](https://github.com/danmcduff/iphys-toolbox/blob/65deeb46aea80c04009fe304a6612e4ef1497f08/CHROM_DEHAAN.m).

## What this means for PulseTrace

Our POS belongs to the standard method family, but is not a bit-for-bit reference
implementation. Dividing by overlap counts changes the boundary envelope; in
the fully overlapped interior the divisor is approximately constant. Window
rounding and first/last-window indexing also differ. These are testable
implementation differences, not proof that averaging caused our failed readings.

Likewise, the previous failure of `chrom_window` is evidence about that particular
adaptation. It is not a benchmark of the short-window CHROM used by Toolbox and
iPhys. Method names alone do not define equivalent pipelines.

Our motion/area exclusions, 35% concentration criterion, and tied-majority
rejection are custom engineering choices. More abstentions can follow from those
choices. A comparator returning more numbers does not establish greater accuracy;
periodic artifacts may also yield strong peaks or patch agreement.

Priority is a frozen, paired reference-parity study: separate POS source changes
from detrending/filter changes, include a short-window CHROM baseline, and retain
identical timestamps, support, filters and motion exclusions for controlled
source-only comparisons. Full upstream-configuration comparisons should be
reported separately because their filters and support differ. No settings should
be selected to match a usual resting BPM.

Existing saved RGB means support signal-stage comparisons. They cannot reproduce
upstream face crops, different skin masks, pixel rejection, or video-based neural
models. Those require original frames and appropriate model/runtime inputs.
Published packages were inspected, not installed or benchmarked here. No upstream
code was copied into PulseTrace, and no estimator default was changed by this
review. Natural pulse accuracy still needs synchronized independent reference
measurements; a manual session-average count cannot validate individual windows.
