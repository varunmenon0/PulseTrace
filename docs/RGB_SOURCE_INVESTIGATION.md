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
