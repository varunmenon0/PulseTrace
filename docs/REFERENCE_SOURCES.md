# Paired reference-source study

This study implements independent POS and short-window CHROM source adapters,
checks their waveform fidelity against pinned rPPG-Toolbox functions, and
compares them through PulseTrace's unchanged final processing. Live defaults
remain unchanged. No method is chosen using a person's expected heart rate.

The [protocol](../examples/extraction-experiments/reference-protocol.json) was
committed as `e6257bf` before evaluation. Upstream files are pinned to Toolbox
commit `b7500b848f84ad7f86e277b4612563b69f4f88f9`; see the
[source review](PIPELINE_REVIEW.md) and
[source manifest](../examples/extraction-experiments/upstream-sources.json).

## What is compared

| Name | Source processing |
|---|---|
| `green`, `pos` | Existing PulseTrace source algorithms, on the paired support |
| `pos_sum_control` | Reverse only the local POS overlap-count division; retain local rounding and window coverage |
| `pos_reference_source` | Ceiling-length 1.6 s POS overlap-add, matching the upstream exclusive endpoint convention |
| `chrom_window` | Previous whole-window CHROM-axis adaptation |
| `chrom_reference_source` | 1.6 s even-length windows, third-order 0.7–2.5 Hz axis filters, variance ratio, Hann 50% overlap-add |
| `chrom_sharedband_source` | Same short-window structure, with the internal third-order axis band changed to 40–200 BPM; explicitly an adaptation |

All sources pass through the same existing linear detrend, fourth-order 40–200
BPM final filter, one-second edge trim, Welch/log-peak calculation, and rejection
criteria. CHROM's internal axis filters are intrinsic to its source calculation;
they are recorded above and are not silently equated with the shared final filter.
The reference axis band suppresses rates above 150 BPM; those cases remain in
the broad synthetic comparison.

This is **not a full upstream pipeline reproduction**. In particular, the paired
POS study does not apply Toolbox's downstream smoothness-prior detrend and
first-order filter. Its source alone is isolated under shared final processing.
An additional finite-waveform parity check exercises that complete POS function,
but the study does not compare full-pipeline camera accuracy.

## Common support and preserved baseline

After identical timestamp resampling, all methods use the longest prefix covered
by complete short CHROM windows. Its unfinished tail is removed for every method;
it is never zero-padded. Window length is computed from the actual resampled
rate, including its floating-point value, rather than an assumed nominal FPS.
Each estimate records rate and waveform start/end/count.

At least ten seconds must remain on this common prefix or all methods abstain.
The original live window, original selected clean interval, and original region
eligibility are retained separately. Motion/area exclusions and consensus
eligibility are never relaxed after trimming. Original untrimmed baseline votes
are separate from the paired-prefix baseline; changing support can change a vote
even when the source method is unchanged.

Sessions are replayed with their archived policies and reset boundaries. Every
original window must match replay exactly before source comparison proceeds.
Explicit resets and timestamp gaps are preserved, including the latest webcam
recording's startup reset. No favorable windows or patches are selected by outcome.

## Waveform fidelity

`verify_reference_sources.py` checks the Git blob hashes of three inspected
upstream files, then loads only the named mathematical functions. It avoids
upstream package initialization and GPU dependencies. Removed NumPy `np.mat` is
mapped to `np.asmatrix` in the upstream function's isolated namespace only.

Nine finite synthetic cases cover 15, 29.97 and 30 FPS and rates 48, 100 and
174 BPM. Maximum absolute waveform differences were:

- POS source accumulation: **4.44e−15**.
- Complete POS-function waveform, including an independently solved smoothness-prior system and its original filter: **6.07e−14**.
- Short-window CHROM source: **2.78e−17**.

Flat source axes return zero locally. Non-flat singular POS axes fail explicitly
rather than inventing a coefficient. Upstream unguarded singular outputs are
undefined; finite-waveform parity claims do not include them. These guards
are disclosed differences, not evidence of improved accuracy.

## Synthetic results

The fixed grid has 576 pulse-present RGB traces and 60 pulse-absent controls.
It spans three base colors, three pulse-color directions, four rates, two frame
rates, four lighting profiles, and two fresh noise seeds. All methods share each
input exactly. These are the previously inspected stress families; new seeds do
not establish an unseen population holdout. Relative-color cases are dependent,
and these arbitrary RGB directions are not a model of physiological skin diversity.

| Source | Returned / 576 | Returned-set MAE (BPM) | Errors >5 BPM | No-pulse candidates / 60 |
|---|---:|---:|---:|---:|
| Green | 576 | 31.995 | 324 | 36 |
| Local POS | 576 | 21.046 | 216 | 24 |
| POS sum-only control | 576 | 21.046 | 216 | 24 |
| Reference POS source | 576 | 21.046 | 216 | 24 |
| Whole-window CHROM axes | 483 | 11.715 | 87 | 18 |
| Reference short-window CHROM | 492 | 15.982 | 144 | 24 |
| Shared-band short-window CHROM | 483 | 11.843 | 117 | 18 |

Abstentions are not zero-error cases. The machine-readable report also includes
the common accepted set (465 pulse-present cases), profile/color-direction
breakdowns, and separate no-pulse control counts. All seven sources returned a
false candidate in all twelve two-light no-pulse cases. Short-window sources
therefore do not establish protection against periodic lighting here.

POS overlap normalization alone changed errors negligibly and left the number
of errors and no-pulse candidates unchanged. Reference CHROM did not consistently
improve this broad stress suite. Its narrower internal filter and the arbitrary
color model limit interpretation; these results cannot rank human-camera accuracy.

For descriptive context, the 432 pulse-present cases inside the reference
CHROM internal band yielded 381 returned readings, 6.197 BPM returned-set MAE,
and 96 errors over 5 BPM. The 144 cases at 174 BPM yielded 111 readings and
49.567 BPM MAE. The narrower filter explains part of the broad-rate degradation;
substantial errors also remain inside its band. This subgroup breakdown was not
used to change the source, filter, or method selection.

## Saved natural sessions

All four existing development archives were included. Counts are source-level
quality-gated patch votes, **not** new live display outputs or accuracy scores.
The latest recording has eight windows; the other archives have 8, 13 and 5.

| Session | Original untrimmed POS | Paired local POS | Sum control | Reference POS | Whole-window CHROM | Reference CHROM | Shared-band CHROM |
|---|---:|---:|---:|---:|---:|---:|---:|
| webcam-test-4 | 3 | 3 | 3 | 3 | 2 | 2 | 0 |
| webcam-test-5 | 2 | 3 | 2 | 2 | 5 | 2 | 3 |
| webcam-lighting-1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| webcam-tracking-1 | 1 | 1 | 1 | 1 | 0 | 1 | 1 |

All 34 original face-window events replayed identically. In the latest session,
paired local POS, summed POS and reference POS accepted the same window, around
77 BPM. Reference CHROM accepted that window too. Shared-band CHROM instead
accepted a different window around 91 BPM. Neither candidate has a synchronized
independent pulse reference; availability or cross-method agreement does not
establish correctness. The observed changes do not justify a live default switch.

## Reproduce

```sh
python scripts/compare_reference_sources.py --output outputs/reference-source-comparison \
  --samples outputs/webcam-test-4/samples.jsonl \
  --samples outputs/webcam-test-5/samples.jsonl \
  --samples outputs/webcam-lighting-1/samples.jsonl \
  --samples outputs/webcam-tracking-1/samples.jsonl
```

Omit `--samples` for the synthetic suite alone. `synthetic-comparison.json`
contains all cases, protocol/source checksums, package versions and scores.
Each private session folder includes its original face replay and
`source-comparison.json`, retaining original votes, masks, selected interval,
paired waveform support, patch outcomes and consensus. Original files stay
untouched. Generated outputs, source downloads and recordings are not committed.

For source fidelity, obtain the pinned `POS_WANG.py`, `CHROME_DEHAAN.py` and
`unsupervised_methods/utils.py` listed in the manifest, place their basenames in
a separate local directory, then run:

```sh
python scripts/verify_reference_sources.py \
  --upstream-dir outputs/reference-source-check/upstream \
  --output outputs/reference-source-check
```

The script refuses unpinned files before loading functions and writes
`source-parity.json`. Dependencies are the existing NumPy/SciPy environment;
this does not install either complete upstream package. Baseline tests also
confirm that ordinary `analyze` calls retain their original support and results.
