# Why larger-face PulseTrace sometimes picks the wrong rate

The two biggest discrepancies in the second manually marked recording had a common feature. The larger-face signal already contained a peak close to the tap rate, but a different peak carried more power. The table shows local spectral peaks before interpolation. The percentages measure power relative to the strongest peak in that window.

| Returned BPM | Manual BPM | Strongest peak | Second peak | Relative power of second peak |
|---:|---:|---:|---:|---:|
| 85.9 | 71.3 | 85.7 | 72.1 | 59% |
| 54.7 | 71.9 | 54.2 | 72.2 | 70% |

These are retrospective examples. The taps establish approximate timing and have human reaction error. They cannot identify whether movement, lighting, or another source generated either peak. Several adjacent windows share frames.

## What differs between pipelines

- **Which frequency wins.** PulseTrace resamples timestamped RGB, extracts POS over 1.6-second subwindows, filters to 40–200 BPM and uses the most powerful in-band Welch peak. It checks the share of nearby power and compares against a green-channel estimate. If green is unavailable, the default can still display POS. Narrowing the passband would risk suppressing real rates, and the two competing frequencies in each example already lie inside it. Making green mandatory previously halved comparable readings on the second manual recording, from ten to five. The percentage describes spectral concentration and has no calibration as a probability of correctness. [Signal calculation](../src/pulsetrace/signal.py) · [Face sampling and scoring](../src/pulsetrace/face_skin.py) · [Paired green-policy audit](REQUIRED_METHOD_SUPPORT.md)
- **Motion and uneven light.** PulseTrace averages screened pixels over a large landmark-defined face region. POS normalizes color, but changes in the mix of skin, shadow and reflections can introduce energy in the pulse band. Wang and colleagues tracked corresponding skin pixels over time and pruned locally corrupted measurements before combining them. Landmark tracking and averaging three region means alone do not implement this pixel-level correspondence. Stored means have already discarded it. The existing local mask study also found that accepting more windows can admit periodic artifacts. [PulseTrace pixel selection](../src/pulsetrace/recovery.py) · [Spatial-redundancy paper](https://pure.tue.nl/ws/files/4010459/711744906924041.pdf) · [POS paper](https://pure.tue.nl/ws/portalfiles/portal/31563684/TBME_00467_2016_R1_preprint.pdf) · [Mask experiments](SKIN_GLARE_COMPARISON.md)
- **Suppressing artifacts before pulse extraction.** ASF attenuates unusually strong red-channel frequency components. CDF emphasizes frequencies with a pulse-like color direction. The probes applied each before our usual POS stage. CDF used the common PulseTrace band for comparison. LGI and OMIT instead removed a dominant RGB direction before reading the residual green signal, following the public implementations. The earlier independent upstream POS comparison already found close agreement on the public clip. [ASF](https://pmc.ncbi.nlm.nih.gov/articles/PMC5480591/) · [CDF](https://pure.tue.nl/ws/files/72621473/FG2017_camera_ready_submission.pdf) · [Toolbox LGI](https://github.com/ubicomplab/rPPG-Toolbox/blob/main/unsupervised_methods/methods/LGI.py) · [Toolbox OMIT](https://github.com/ubicomplab/rPPG-Toolbox/blob/main/unsupervised_methods/methods/OMIT.py) · [PulseTrace upstream comparison](INDEPENDENT_BASELINE_VALIDATION.md)
- **Bodly's displayed rate.** Inspection of the public client bundle found a 1280×720, 30 FPS ideal request, forehead and cheek sampling, motion correction using face position and size, and quality weights incorporating the fundamental and its second harmonic. Repeated, nearby candidates influence updates, and a previous display value can persist. These choices can make a display steadier. This inspection provided no matched accuracy measurements. The local camera report delivered 30 FPS and advertised no manual exposure, white-balance or focus modes. A higher FPS request or a browser camera lock therefore has little supporting evidence on this device. [Bodly monitor](https://bodly.app/tools/online-heart-rate-monitor) · [Inspected public widget](https://bodly.app/_next/static/chunks/4028-72ec145f3488da73.js) · [PulseTrace camera controls](CAMERA_CONTROLS.md)

## Same-frame experiments

The offline probe reproduced all 76 archived baseline window decisions and BPM values exactly. Each variant retained the original selected frame indices, motion exclusions, final filter, peak cutoff and whole-face green comparison. Regional combinations required all three original regions to be usable. One variant averaged regional RGB before POS, a second combined normalized regional POS waveforms using peak-quality weights, and a third combined normalized regional spectra by geometric mean. These isolate three fusion ideas and are independent approximations of the published approaches.

The last probe compared the current whole-face spectrum with the latest disjoint earlier spectrum ending within one update interval (2.1 seconds, allowing scheduling variation) of the current window's start. It took their geometric mean at each frequency. Without that history it used the baseline. This exploratory rule was suggested by the two outliers. The estimator never reads the reference BPM. Every result below is a development result.

| Probe | Manual 2 returned / scored | Mean absolute difference from taps (BPM) | Public returned / scored | Mean absolute difference from contact (BPM) | Manual 1 returned |
|---|---:|---:|---:|---:|---:|
| Larger-face POS | 12 / 10 | 5.70 | 25 / 24 | 1.74 | 15 |
| ASF then POS | 12 / 10 | 5.70 | 25 / 24 | 1.79 | 15 |
| CDF then POS | 5 / 5 | 12.88 | 21 / 21 | 6.25 | 8 |
| LGI | 14 / 12 | 6.42 | 25 / 24 | 1.82 | 18 |
| OMIT | 14 / 12 | 6.42 | 25 / 24 | 1.82 | 18 |
| Equal region RGB | 6 / 6 | 13.37 | 12 / 11 | 1.83 | 7 |
| Quality-weighted regional waveforms | 13 / 13 | 10.15 | 12 / 11 | 1.75 | 18 |
| Regional spectral agreement | 6 / 6 | 12.17 | 11 / 10 | 1.41 | 12 |
| Previous disjoint spectrum | 10 / 9 | 2.14 | 24 / 23 | 2.44 | 15 |

Manual 2 had 24 windows, 22 reference-eligible. The public subject-20 clip had 28 windows, 25 eligible. Manual 1 had 24 windows and zero eligible references. Returned counts include only fresh estimates. Different methods can score different windows. On the eight shared scored manual windows, prior-spectrum weighting improved 6.22 to 2.16 BPM. On the 23 shared scored public windows it worsened 1.81 to 2.44 BPM. The two manual outliers moved to 72.1 and 75.0 BPM. This fixes specific errors while introducing a measurable accuracy and availability cost elsewhere.

**Synthetic controls.** All probes abstained on constant RGB. A sinusoidal change in RGB at 84 cycles per minute produced 84 BPM across all methods with no human pulse present. In a second controlled check with an actual preceding spectrum and green comparison, the history rule followed steady 72 BPM, abstained after a 72-to-96 step, and returned 75.1 after a 96-to-72 step. The baseline returned 96.0 and 72.0 on those step windows. These controls show the risk of carrying old spectral evidence into a real rate change.

## Decision and reproduction

Keep the larger-face estimator as the live default. History is a promising clue to peak ambiguity but fails the public comparison and rate-step check. The next discriminating offline experiment is to reconstruct tissue-aligned pixel tracks from saved video and test whether a competing peak is also present in a motion or stationary-background trace. Fix the ranking rule before scoring fresh participants with synchronized contact measurements. Compare common-window error, returned counts, the largest errors and recovery after a changing rate. An approximate resting range supplies none of those window-level labels.

Use a new output filename. The report contains per-window candidates, the two strongest local peaks, and shared-window metrics. Data and generated reports stay local.

```sh
.venv/bin/python scripts/probe_rgb_leads.py \
  outputs/webcam-manual-validation-2-analysis \
  outputs/independent-baseline-validation-3 \
  outputs/webcam-manual-validation-1-analysis \
  --output outputs/rgb-probe-replay.json
```

## Bodly-inspired motion, sampling and display replay

The offline follow-up decoded the same three videos and verified each sequence against its archived frame hash. All 76 baseline decisions and frame selections reproduced. The regional pipeline combined forehead and cheek POS waveforms using the fraction of power around the strongest frequency and its second harmonic (±0.12 Hz), then squared quality-odds weights. It compared the original mixture with a mixture after removing motion correlated with face position, size and velocity by ridge regression. The choice used spectral quality and agreement with motion. A second pair sampled the same three 7×5 skin grids either at landmark coordinates or using forward/backward-checked optical flow. Points returned to their landmark grid after flow failure or excessive drift. These experiments used PulseTrace's existing 12-second windows, filters, green comparison and capture cadence. The optical-flow experiment is an independent sampling idea. Bodly's public code shows landmark-based region sampling. [Public client](https://bodly.app/_next/static/chunks/4028-72ec145f3488da73.js) · [Pixel tracking study](https://pure.tue.nl/ws/files/4010459/711744906924041.pdf)

| Method | Manual 2 returned / scored | Manual mean absolute difference (BPM) | Public returned / scored | Public mean absolute difference (BPM) | Manual 1 returned |
|---|---:|---:|---:|---:|---:|
| Larger-face baseline | 12 / 10 | 5.70 | 25 / 24 | 1.74 | 15 |
| Baseline with two-window confirmation | 6 / 5 | 2.85 | 22 / 22 | 1.47 | 14 |
| Three regional signals with harmonic weights | 10 / 10 | 12.86 | 12 / 11 | 1.75 | 17 |
| Regional signals with motion correction and harmonic weights | 10 / 10 | 12.80 | 12 / 11 | 1.68 | 15 |
| Landmark-positioned skin grids | 12 / 11 | 12.77 | 11 / 10 | 1.81 | 16 |
| Optical-flow skin grids | 9 / 9 | 16.69 | 10 / 9 | 1.44 | 15 |
| Optical-flow grids with motion correction | 9 / 9 | 16.36 | 10 / 9 | 1.36 | 15 |
| Optical-flow grids with motion correction and two-window confirmation | 4 / 4 | 18.88 | 8 / 8 | 1.19 | 13 |

On manual 2 the maximum difference among fresh larger-face readings fell from 17.18 to 4.11 BPM with confirmation. Every surviving estimate is numerically identical to baseline. At five additional updates its display retained an older confirmed reading. The public clip had four such updates. Held values are excluded from the accuracy columns. As a separate check on the number a person would actually see, scoring fresh and held displays together gave a mean difference of 3.17 BPM on ten marked manual windows, and 1.75 BPM on 25 public windows. The worst visible public discrepancy grew to 8.31 BPM with retention, compared with 5.54 among fresh confirmed readings. In both previously identified manual outliers, a fixed upper-left corner produced no accepted POS estimate, so this background comparison could not attribute either peak to global lighting. Following a point smoothly also cannot establish that it carries a usable pulse.

A window-level replay of four earlier two-second webcam logs checked presentation availability separately. On webcam-noise-check-1 (the 18/21 run), 15 windows still displayed a fresh confirmed estimate and two displayed a held estimate. On webcam-controls-1 there were 10 fresh and seven held across 21 windows. On webcam-face-paired-1 and webcam-skin-glare-1 there were respectively seven and four fresh across 37 windows each. These logs provide no per-window reference here. They show how much confirmation can thin out the display in difficult sessions.

**Synthetic controls.** With constant color, both regional variants abstained even with oscillating face coordinates. With periodic color at 84 cycles/minute, both returned approximately 84 with stationary coordinates, motion at 108 cycles/minute, and motion at 84 cycles/minute. A steady colored light can therefore pass the same confirmation rule as a steady pulse.

To reproduce one comparison from the repository root, choose a new output file:

```sh
.venv/bin/python scripts/probe_motion_fusion.py \
  outputs/webcam-manual-validation-2-analysis \
  outputs/webcam-manual-validation-2/vid.avi \
  --output outputs/motion-confirmation-replay.json
```

Use the corresponding manual-1 folders for the unscored recording. For the public comparison use `outputs/independent-baseline-validation-3` and `outputs/baseline-validation-data/subject20/vid.avi`. Frame hashes, window start/end times and selected support hashes must match the source report. The experiment produces separate held and fresh values for every window. These same-subject, overlapping development windows support an optional confirmation display; the regional and optical-flow methods remain offline.

## Harmonic quality and four-second regional confirmation

The harmonic probe measured the share of existing 40–200 BPM spectral power within ±0.12 Hz of a candidate and its second harmonic. One variant scored the strongest peak, as Bodly's browser code does. The other compared local peaks with at least half the maximum peak power. Both used the browser's 0.55 quality cutoff while preserving PulseTrace's larger-face signal and green comparison. Published harmonic SNR often centers its bands on a contact reference. Here we centered the bands on the camera candidate, and the score measures concentration. [Bodly public browser code](https://bodly.app/_next/static/chunks/4028-72ec145f3488da73.js) · [Published harmonic SNR definition](https://iopscience.iop.org/article/10.1088/0967-3334/35/9/1913/pdf#page=11)

The second probe checked whether the trailing four seconds agreed with the regular 12-second larger-face candidate. It used the full filtered tail for a Hann periodogram and required at least two of the three usable regions to be within 5 BPM of that candidate. We tested regional agreement as both a required check and an alternate vote when green disagreed. This was a same-window replay of the idea behind Bodly's short scan, with PulseTrace's original update schedule and frame selection.

| Method | Manual 2 returned / scored | Manual mean absolute difference (BPM) | Public returned / scored | Public mean absolute difference (BPM) | Manual 1 returned | New webcam run returned |
|---|---:|---:|---:|---:|---:|---:|
| Larger-face baseline | 12 / 10 | 5.70 | 25 / 24 | 1.74 | 15 | 7 |
| Harmonic quality or harmonic ranking | 1 / 1 | 8.54 | 22 / 21 | 1.38 | 9 | 1 |
| Required four-second regional agreement | 1 / 1 | 8.54 | 7 / 7 | 1.81 | 8 | 0 |
| Four-second regional agreement as a tiebreak | 12 / 10 | 5.70 | 25 / 24 | 1.74 | 15 | 8 |

All 98 archived baseline decisions and returned rates reproduced exactly. Both harmonic variants made identical decisions. They suppressed both marked outliers and also withheld nine of the original ten scorable manual readings. The regional tiebreak added one reading across the four recordings. In the latest unreferenced webcam run it would have enabled a confirmed readout near 77 BPM at roughly 31 seconds, about ten seconds before the first displayed reading. That earlier appearance has no accuracy label. The original run had eight method disagreements, seven low-quality windows and seven estimator readings, of which two were shown fresh. The live estimator and confirmation settings were kept as tested previously.

The cleaner webcam-noise-check-1 recording independently reproduced 18 fresh estimates across 21 windows. Both harmonic variants returned eight. Requiring short regional agreement returned four. Using regional agreement only to break ties returned the same 18 BPM values in the same windows. This recording has no timed reference, so these counts measure availability. Including this check, the probes covered 119 windows.

In separate synthetic controls, constant color failed both probes. A periodic global color change passed both, including when the stronger component sat at twice the underlying frequency. That case returned 168 BPM from a constructed 84/168 cycles-per-minute mixture.

Reproduce from the repository root with a new output file:

```sh
.venv/bin/python scripts/probe_rgb_leads.py \
  outputs/webcam-manual-validation-2-analysis \
  outputs/independent-baseline-validation-3 \
  outputs/webcam-manual-validation-1-analysis \
  outputs/webcam-confirm-1 \
  outputs/webcam-noise-check-1 \
  --output outputs/bodly-harmonics-replay.json
```

## Browser scan as a combined pipeline

The public Bodly heart-rate widget uses camera-frame callbacks to avoid duplicate frames and prefers capture or presentation timestamps when they are close to the browser clock. MediaPipe runs on the GPU when available and falls back to the CPU. Tracking runs less often when inference slows. The sample path smooths landmark motion with a speed-dependent filter, downsizes a tight crop, and caches skin-screened membership for forehead and cheek polygons. The camera setup tries capability-dependent zoom, exposure compensation and manual locks. Browser settings and tracker masks need a fresh capture comparison. [Public widget](https://bodly.app/_next/static/chunks/4028-72ec145f3488da73.js)

Bodly accumulates overlapping POS segments, bandpasses and clips the waveform, combines the three regions with harmonic quality weights and evaluates an optional motion correction. Its early path checks for agreement across all three regions and the combined waveform. The regular path checks every half second, confirms repeated candidates and can fall back to a median of agreeing eight-second windows. The results code also derives beat timing and other metrics and passes some results to analytics and embedded consumers. This PulseTrace experiment covers pulse rate and display timing using the saved RGB and geometry. [Public widget](https://bodly.app/_next/static/chunks/4028-72ec145f3488da73.js)

The independent replay used the existing POS sum control, 30 Hz interpolation, SciPy filters and spectral analysis, quality-weighted regional fusion, motion regression, a short startup check and repeated rolling candidates. The scan uses the recorded parent regions and its own availability rule. A separate fixed-support variant verifies the selected frame-index hashes in the reference report and uses the original clean intervals and region exclusions, with the alternate signal chain. Reported time starts at the first archived sample and excludes camera preparation. Both methods were scored at the original window endpoints, against the corresponding nominal reference where available. Only fresh readings count in the table.

| Recording | Larger-face returned / total | Fixed-support regional scan | Rolling scan at original endpoints | First unconfirmed baseline estimate → first confirmed scan estimate |
|---|---:|---:|---:|---:|
| Cleaner webcam | 18 / 21 | 2 / 21 | 2 / 21 | 12.5 s → 15.0 s |
| Manually marked webcam | 12 / 24 | 6 / 24 | 5 / 24 | 12.5 s → 6.5 s |
| Public contact-reference video | 25 / 28 | 10 / 28 | 24 / 28 | 12.5 s → 6.5 s |
| Latest webcam | 7 / 22 | 9 / 22 | 7 / 22 | 14.5 s → 19.5 s |

On the marked recording the mean difference was 5.70 BPM on ten baseline windows and 8.15 BPM on four rolling scan windows, with one common scored window. On the public clip the mean difference was 1.37 BPM for baseline and 1.14 for the rolling scan on 21 shared scored windows. The webcam availability loss blocks promoting the combined scan. The browser review points to adaptive landmark smoothing and cached pixel sampling as distinct inputs for an independent same-frame comparison.

In synthetic controls, constant color produced no reading. Periodic global color variation at 60, 84 and 144 cycles/minute produced corresponding long-window estimates and early estimates within 1.2 BPM. This demonstrates how motion or light can mimic a pulse when all regions are exposed to the same variation.

Reproduce with a fresh output filename:

```sh
.venv/bin/python scripts/probe_browser_scan.py \
  outputs/webcam-noise-check-1 \
  outputs/webcam-manual-validation-2-analysis \
  outputs/independent-baseline-validation-3 \
  outputs/webcam-confirm-1 \
  --output outputs/browser-scan-comparison.json
```

## Isolating the pixel sampler on saved video

The follow-up decoded 5,563 frames across the three archived videos with the same Face Landmarker model. It checked the model hash, decoded frame hash, timestamps and original selected frame indices. Every regional variant used the same three parent polygons, original motion exclusions, original pose for motion regression and the same regional signal chain. The variants changed how pixels were selected. The production larger-face estimate is included as context. The original regional sampler is the direct control for the sampling changes.

The crop variants use a tight rectangle around the three polygons, with a maximum edge of 192 pixels. The skin variants test the existing color screen, cached membership keyed to the rounded geometry, and an independently implemented speed-dependent smoother on the polygon coordinates. The face-region masks differ from Bodly's. [Bodly public widget](https://bodly.app/_next/static/chunks/4028-72ec145f3488da73.js)

| Sampler | Manual 2 returned / scored | Manual mean absolute difference (BPM) | Public returned / scored | Public mean absolute difference (BPM) | Manual 1 returned |
|---|---:|---:|---:|---:|---:|
| Production larger-face context | 12 / 10 | 5.70 | 25 / 24 | 1.74 | 15 |
| Original fractional regional sampler | 6 / 5 | 10.03 | 10 / 9 | 0.88 | 12 |
| Integer mask with inset boundary | 10 / 8 | 5.71 | 11 / 10 | 1.39 | 12 |
| Integer mask including boundary, native or 192-pixel cap | 6 / 4 | 2.80 | 12 / 10 | 1.45 | 13 |
| Current-frame skin screen | 6 / 4 | 2.80 | 10 / 9 | 1.06 | 12 |
| Cached skin screen | 6 / 4 | 2.95 | 10 / 9 | 1.06 | 12 |
| Smoothed landmarks with cached skin screen | 2 / 0 | — | 10 / 9 | 0.92 | 13 |

Every crop already fit the 192-pixel cap. Native and capped outputs were identical across the tested videos. All samplers extracted RGB for all three regions on every input frame. The returned counts reflect how often the resulting waveform met the same spectral cutoff on the original clean support. In the five scored manual windows shared with the original fractional sampler, the inset integer mask reduced mean difference from 10.03 to 4.38 BPM. On the nine shared public windows it increased the difference from 0.88 to 1.01 BPM. The full-boundary version improved two shared manual windows from 14.72 to 0.89 BPM, with two more scored estimates that the original regional sampler withheld.

All four scored estimates from the full-boundary crop fell in windows the larger-face estimator withheld for weak spectral support. In a post-hoc fallback comparison, filling only those spectral gaps increased the scored manual readings from 10 to 14 and lowered mean absolute difference from 5.70 to 4.87 BPM. The public clip gained zero such readings. The first manual recording gained one reading and had zero usable timed references. The fallback is an offline lead for fresh recordings with synchronized references. This experiment provides no natural-video test of actual downsampling because every crop was small enough to use its original resolution.

A separate synthetic check confirmed that the sampler preserves uniform RGB through resizing, rejects clipped pixels from screened means, caches membership on repeated geometry, and resets the smoother after a time gap.

Reproduce using the original saved video, the matching archive and a fresh output filename:

```sh
.venv/bin/python scripts/probe_crop_sampling.py \
  outputs/webcam-manual-validation-2-analysis \
  outputs/webcam-manual-validation-2/vid.avi \
  --output outputs/crop-sampling-comparison.json
```

### Region width and boundary weighting

This follow-up again decoded the same 5,563 frames and kept the selected support, pose inputs, motion exclusions, pulse calculation and quality cutoff fixed. The wider geometry expands each parent polygon 25% about its centroid and intersects it with the existing face mask, including the eye and mouth exclusions. It tests the broader coverage seen in Bodly's sampler using PulseTrace landmarks. A separate edge treatment weights pixels by distance from the mask boundary until they are three pixels inside. We compared that treatment on both polygon sizes and tested the existing skin screen on the wider masks. [Bodly public widget](https://bodly.app/_next/static/chunks/4028-72ec145f3488da73.js)

| Sampler | Manual 2 returned / scored | Manual mean absolute difference (BPM) | Public returned / scored | Public mean absolute difference (BPM) | Manual 1 returned |
|---|---:|---:|---:|---:|---:|
| Native full-boundary control | 6 / 4 | 2.80 | 12 / 10 | 1.45 | 13 |
| Existing polygon size with edge weights | 9 / 7 | 4.40 | 10 / 9 | 1.01 | 12 |
| Wider polygons | 7 / 5 | 5.29 | 12 / 10 | 1.37 | 11 |
| Wider polygons with edge weights | 7 / 5 | 4.81 | 11 / 9 | 0.99 | 12 |
| Wider polygons with skin screening | 9 / 7 | 6.25 | 12 / 10 | 1.37 | 12 |

On the four scored manual windows shared with the full-boundary control, weighting the edges of the original polygons reduced the average difference from 2.80 to 1.90 BPM. On nine shared public windows it moved from 1.08 to 1.01 BPM. The averages in the table reflect all readings each method returned, including extra manual readings from the weighted sampler.

The same offline fallback rule from the prior experiment applied only to larger-face spectral rejections. Edge weighting recovered the same four marked windows, with errors of 3.16, 3.27, 0.87 and 0.31 BPM. The combined result returned 14 scored estimates at 4.61 BPM mean difference, compared with 14 at 4.87 BPM for the full-boundary fallback and 10 at 5.70 BPM for production alone. Each wider variant recovered just one scored gap and its error was 8.56 BPM. The public recording added zero fallback estimates. The second manually marked session remains the only scored webcam recording for these decisions. Use the same replay command above with a fresh output filename to include the geometry variants.

Separate synthetic checks verified uniform color across the geometry variants, missing landmarks and exclusion of clipped pixels in the skin-screened variant.

### Public-widget contours with repeated scan updates

This experiment used the MediaPipe landmark indices for the forehead and cheeks observed in the public widget. OpenCV filled the ordered contours in a tight crop. Separate lanes evaluated the full mask, the existing skin and glare screen per frame, cached skin membership, and cached membership after PulseTrace's experimental landmark smoother. Every crop fit within the 192-pixel cap. Each fixed-window lane used the same original exclusions, frame-index hashes, pose inputs and regional estimator as the preceding comparison. [Bodly public widget](https://bodly.app/_next/static/chunks/4028-72ec145f3488da73.js)

The second comparison fed the resampled RGB into the same browser-scan replay, including the short regional agreement check, harmonic weighting, motion regression and two successive candidates within 5 BPM. Fresh means a newly accepted candidate. The rolling scan uses its own tracking availability rule and is sampled at the original window endpoints for scoring.

| Sampling and scan | Manual 2 returned / scored | Manual mean absolute difference (BPM) | Public returned / scored | Public mean absolute difference (BPM) |
|---|---:|---:|---:|---:|
| Original regions, rolling | 5 / 4 | 8.15 | 24 / 22 | 1.13 |
| PulseTrace edge weights, rolling | 8 / 6 | 1.94 | 24 / 22 | 1.22 |
| Public-widget contours, rolling | 5 / 5 | 14.40 | 27 / 24 | 1.46 |
| Public-widget contours with cached screen, rolling | 5 / 5 | 14.52 | 27 / 24 | 1.47 |
| Public-widget contours with smoothing and cached screen, rolling | 10 / 9 | 14.47 | 26 / 23 | 1.50 |
| PulseTrace edge weights, fixed support | 9 / 7 | 4.40 | 10 / 9 | 1.01 |
| Public-widget contours, fixed support | 8 / 7 | 14.35 | 12 / 10 | 1.59 |
| Public-widget contours with smoothing and cached screen, fixed support | 11 / 10 | 15.54 | 12 / 10 | 1.65 |

On the three manual reference windows shared by the original and edge-weighted rolling scans, mean difference fell from 10.40 to 1.18 BPM. On the 22 shared public windows it rose from 1.13 to 1.22 BPM. In the marked session the edge-weighted scan produced 43 fresh half-second updates versus 30 for the original regions. Its first estimate appeared at the same 6.5 seconds into capture. Half-second updates overlap and are not independent accuracy observations.

Restricting the rolling edge-weighted scan to larger-face spectral rejections recovered the same four scored manual readings as the fixed-window fallback and produced the same 4.61 BPM overall mean difference. The smoothed widget contours recovered three scored gaps, two with errors over 17 BPM. No rolling fallback recovered a spectral gap on the public clip. Manual 1 had no usable reference. The replay therefore supports further testing of PulseTrace edge weighting and repeated candidates together. The tested widget contours, cached screening and smoothing have mixed availability and worse marked-session errors.

The saved-camera comparison uses the local MediaPipe model, existing landmarks and original frame cadence. Browser-specific capture settings, detector scheduling and exact CSS/canvas rendering are outside this experiment. A synthetic frame verified contour filling, cache reuse, clipped pixel rejection and clearing the sampler after face loss. The same saved-video replay command above now includes the contour lanes and writes fresh and held values in a separate rolling section.

### Contour fallback with recent-reading agreement

The replay tried the fixed-support widget contours only after a larger-face spectral rejection. A candidate had to be within 5 BPM of the median of the last three fresh larger-face estimates, with at least two available in the previous 12 seconds of the same session. Method disagreements stayed under the original policy. Recovered values and held display values never entered the history. The rule used no timed marks to make a decision.

| Recording | Larger-face returned / scored | Ungated contour fallback returned / scored | History-gated contour fallback returned / scored |
|---|---:|---:|---:|
| Manual 1 | 15 / 0 | 17 / 0 | 15 / 0 |
| Manual 2 | 12 / 10 | 14 / 12 | 12 / 10 |
| Public contact reference | 25 / 24 | 25 / 24 | 25 / 24 |
| Manual 3 | 22 / 21 | 22 / 21 | 22 / 21 |
| Manual 4, side lighting | 21 / 20 | 22 / 21 | 22 / 21 |

Manual 4's 60.6 BPM candidate passed against a recent median of 62.3 BPM and was 0.15 BPM from the nominal tap reference. Across its scored readings, the mean absolute difference moved from 2.17 to 2.07 BPM. Manual 2's history centered at 80.0 BPM and rejected both contour candidates. The 51.0 BPM candidate would have missed the nominal tap reference by 20.49 BPM. The 73.2 BPM candidate would have been within 1.36 BPM of the reference. The history check can withhold a useful reading after recent estimates drift. Manual 1's candidates lacked enough recent accepted readings to evaluate. The comparison covered 124 overlapping windows, with one scored recovery after history gating.

Run against an archived window log and its matching output from the sampling probe. Repeat the `--case` pair for each recording. This experiment stays offline pending stronger evidence from sessions with spectral gaps and reference measurements.

```sh
.venv/bin/python scripts/probe_contour_fallback.py \
  --case outputs/webcam-manual-validation-4-analysis/capture/stream.jsonl \
         outputs/webcam-manual-validation-4-sampling.json \
  --output outputs/contour-history-comparison.json
```

### Quality-filtered reference windows

We repeated the 124-window replay and changed which fresh larger-face estimates could enter the history. The first variant requires a POS peak-power fraction of at least 0.55. The second also requires positive agreement with the green estimate. Both use the last three eligible readings, require at least two in the previous 12 seconds of the same session, and retain the 5 BPM tolerance. When that history is absent the fallback abstains. The fraction describes the concentration of spectral power and is uncalibrated for accuracy.

| Case | Contour BPM | Tap reference BPM | All fresh median | Strong-window median | Strong + green median | Result with strong-window history |
|---|---:|---:|---:|---:|---:|---|
| Manual 2, first candidate | 73.20 | 71.84 | 80.04 | 77.79 | — | Accepted |
| Manual 2, second candidate | 51.00 | 71.49 | 80.04 | 77.79 | — | Withheld |
| Manual 4, side lighting | 60.60 | 60.45 | 62.26 | 63.02 | 63.73 | Accepted |

The 80.04 BPM reading itself had a peak fraction of about 0.70. The lower-quality 85.89 BPM reading had a fraction of about 0.46, and excluding it changed the median enough to recover 73.20 BPM. Green was unavailable for both estimates contributing to the strong-window median, so requiring positive green agreement withheld both candidates in Manual 2. The strong-window rule increased that session's scored readings from 10 to 11 and reduced the mean absolute difference from 5.70 to 5.31 BPM. In Manual 4 it preserved the original fallback recovery. Manual 1, Manual 3 and the public clip had no additional recoveries.

A synthetic check verified that weaker readings cannot enter the strong history, that requiring green agreement can leave the history empty, and that a distant candidate is withheld. The cutoff was fixed for the replay. Both manual cases informed the idea, so its accuracy and availability on fresh recordings remain open. The same command now reports both quality policies with their reference medians and decisions.

### Multi-landmark motion reference

PulseTrace already runs the full MediaPipe face landmark model. This experiment changes which landmarks supply the motion trace for regional contour POS. It replaces the archived forehead centroid and eye span with the median midpoint and separation across six symmetric eye, nose and temple pairs. The same contour RGB, frame indices, motion exclusions, rolling confirmation, quality cutoff and output cadence enter both comparisons. The alternate pose affects the existing motion regression when the analysis support reaches 11.8 seconds. It also leaves the face loss and timestamp gap checks in place.

| Recording | Rolling checks showing a reading, original → multi-landmark | Middle 80% of displayed BPM, width (BPM) | 90th-percentile adjacent change (BPM) |
|---|---:|---:|---:|
| Manual 1 | 86 → 89 of 112 | 8.40 → 8.40 | 0.60 → 0.60 |
| Manual 2 | 69 → 75 of 114 | 24.84 → 24.00 | 1.20 → 0.60 |
| Manual 3 | 94 → 94 of 114 | 3.42 → 3.84 | 0.60 → 0.60 |
| Manual 4, side lighting | 96 → 96 of 114 | 12.60 → 12.30 | 1.02 → 0.60 |
| Public contact reference | 122 → 122 of 131 | 18.00 → 18.00 | 1.20 → 1.20 |

The counts include labeled retained values. Fixed-support comparison still recovered the same two contour gaps at 73.2 and 60.6 BPM under the quality-filtered history rule. At the original comparison endpoints, the rolling mean absolute difference on shared scored windows changed from 14.40 to 13.56 BPM in Manual 2, 1.10 to 1.25 in Manual 3, 3.46 to 3.28 in Manual 4, and 1.46 to 1.44 on the public clip. Broader tracking produced small presentation gains on some recordings, with mixed effects on reference agreement. The experiment remains offline.

Separately, a display-only replay using the median of up to three fresh estimates from the previous six seconds retained all 22 fresh readings from the latest live contour session. The middle 80% of displayed values narrowed from 53.61–57.64 to 53.62–56.76 BPM. The 90th-percentile change between adjacent readings fell from 2.38 to 1.35 BPM. The same check reduced adjacent jumps in three other webcam logs, with mixed effects on whole-session range. A synthetic sustained step from 60 to 75 BPM reached 75 on the second new reading.

The saved-video sampling command above now adds `multi_landmark_motion` to the fixed-support and rolling results. A synthetic pose check recovered a known translation and scale, tolerated an outlier in one pair's separation, and returned missing values when landmarks were unavailable.
