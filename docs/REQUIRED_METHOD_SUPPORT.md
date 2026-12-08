# Optional required method support

Work remains on `codex/rppg-recovery`; nothing is merged. The default agreement
policy is still `flag`. This change adds the explicit `require` policy for
larger-face POS, using the green comparison that already runs on the same RGB.
It changes presentation eligibility, not the measured rate or source processing.

## Acceptance behavior

| Larger-face result | `flag` (default) | `require` |
|---|---|---|
| POS unavailable | Unavailable | Unavailable |
| POS and green accepted, within 5 BPM | Return POS | Return POS |
| POS and green accepted, more than 5 BPM apart | Uncertain | Uncertain |
| POS accepted, green unavailable | Return POS | Uncertain: `insufficient_method_support` |

There is no substitution, averaging, frequency search around a previous rate,
new spectral calculation, lower cutoff or change to camera acquisition. Raw
POS/green results, spectra, motion exclusions, timestamps, selected support and
12-second/two-second window scheduling stay intact. `raw_bpm` retains the
candidate even when the displayed BPM is cleared.

The preview says **Signal needs confirmation** and clears the latest quality
percentage for an unconfirmed result. Missing corroboration also clears any
retained display value under the existing hold policy. Optional temporal
stability history cannot learn from an unconfirmed candidate. Agreement remains
an observational check on shared pixels, not an independent pulse reference.

## Same-sample replay results

These are exploratory comparisons on three already inspected recordings.
There was no threshold sweep or holdout evaluation. All 76 original windows
replayed exactly. Every strict-mode raw decision, RGB sample, quality diagnostic
and selected interval matched its original; only the declared display decision
and policy name could change. Original reference eligibility was retained.

| Recording | Returned windows, flag → require | Comparable windows / eligible, flag → require | Mean absolute difference, flag → require |
|---|---:|---:|---:|
| First manual recording | 15/24 → 15/24 | 0/0 → 0/0 | Not scorable |
| Second manual recording | 12/24 → 7/24 | 10/22 → 5/22 | 5.703 → 2.511 BPM |
| Public subject-20 development recording | 25/28 → 20/28 | 24/25 → 19/25 | 1.741 → 1.401 BPM |

Manual comparisons include unmeasured reaction/input delay and possible tapping
artifacts. The public reference uses automatic contact-waveform beats with the
previously documented clock assumptions; see [the independent baseline
check](INDEPENDENT_BASELINE_VALIDATION.md). These evidence types are not pooled.
Overlapping windows are not independent trials.

In the second manual recording, the five newly withheld readings were:

| Camera candidate | Marked rate on the same support | Signed difference |
|---:|---:|---:|
| 85.9 | 71.3 | +14.6 BPM |
| 80.0 | 71.5 | +8.5 BPM |
| 75.5 | 71.4 | +4.1 BPM |
| 54.7 | 71.9 | −17.2 BPM |
| 72.3 | 72.2 | +0.1 BPM |

The worst comparable difference falls from 17.184 to 3.159 BPM, but a very close
reading is also removed. On the five comparable windows retained by both
policies, the results and differences are identical. Thus the lower accepted-set
average comes entirely from abstention, not improved pulse recovery. Reference
comparison coverage falls from 45.5% to 22.7%. The unreferenced first 54.3 BPM
candidate still passes both methods, so the maximum scored difference must not
be read as a guarantee about every returned value.

The public recording also loses five estimates, including three with absolute
differences below 1.5 BPM. Coverage there drops from 96% to 76%. These losses do
not support making `require` the default or claiming near-continuous detection.

## Controls and research bounds

Separate numeric synthetic checks preserve rates of 48, 84, 126 and 174 BPM
when both methods support them. A periodic channel-dependent color modulation
with no physiological source still passes both methods. This is a known
validity failure, not a successful negative control or a camera benchmark.
Missing POS never falls back to green; missing green cannot seed optional
stability history. Legacy `off` and `flag` archives preserve their behavior.

The [original POS paper](https://pure.tue.nl/ws/portalfiles/portal/31563684/TBME_00467_2016_R1_preprint.pdf)
describes vulnerability to inhomogeneous illumination spectra. Requiring green
support is an engineering guard, not a published solution to that mechanism.
The [rPPG quality-index study](https://www.research-collection.ethz.ch/server/api/core/bitstreams/2d8a03ee-194c-4857-b08f-a32fb6864d6d/content)
evaluates quality metrics against waveform-derived labels and reports dataset,
camera and methodology limitations. It does not justify treating our peak-power
percentage as an accuracy probability or transplanting its threshold here.

## Reproduce

Replay a saved archive without a camera or face model:

```bash
.venv/bin/pulsetrace replay-samples \
  outputs/webcam-manual-validation-2-analysis/capture/samples.jsonl \
  --agreement-policy require --verify-batch \
  --output outputs/webcam-manual-validation-2-required
```

For a deliberate future live comparison, add `--agreement-policy require` to
the usual larger-face webcam command. This remains optional. Archived strict
sessions restore their policy automatically; an explicit `flag` override returns
to the original presentation policy. The source archive and its original event
log are preserved.

The audit checks original replay, strict replay, all raw/support fields and
every referenced or unavailable window. Use a new output directory:

```bash
.venv/bin/python scripts/audit_required_agreement.py \
  --report outputs/webcam-manual-validation-1-analysis/comparison.json \
  --report outputs/webcam-manual-validation-2-analysis/comparison.json \
  --report outputs/independent-baseline-validation-3/comparison.json \
  --output outputs/required-agreement-audit-1
```

Reports include source/report/runtime hashes, all windows, common-window checks,
accepted-set differences and reference-eligible denominators. Private video,
images, marks and generated reports stay ignored and uncommitted. Further work
needs stronger source-quality evidence and reliable reference measurements;
requiring two camera-derived votes does not supply either by itself.

Validation: 668 tests passed, with one optional model-backed integration test
skipped. Source and wheel builds passed; package inspection excluded private
recordings, generated outputs, downloaded models and local environments. The
new unconfirmed preview was visually checked with a placeholder image. No camera
was opened for this development pass.
