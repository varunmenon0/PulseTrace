# Noise-null screen experiment

December 2, 2026, on `codex/rppg-recovery`. This experiment addresses noise-only
false candidates without moving any estimated frequency. It remains optional,
disabled by default, and is not promoted into the webcam display.

The protocol was frozen in `1fc5d0a` before inspecting the new results. The fixed
RGB projection is normalized green minus normalized red. Its spectral power
near the existing candidate is compared with 99 jointly shuffled RGB time series.
Every surrogate uses the same linear detrend, fourth-order 40–200 BPM filter,
one-second edge trim, and Welch calculation. Each null statistic maximizes over
all in-band intervals of width 0.3 Hz, accounting conservatively for frequency
search, including candidates between FFT bins.

The Monte Carlo p-value includes the original observation: `(1 + exceedances)/100`.
Ties count conservatively. Only p ≤0.01 is retained. The
[SciPy permutation-test documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)
describes the finite-resampling correction and exchangeability assumptions.
This implementation batches its custom spectral statistic; it is not a call to
SciPy's association test. The null concerns exchangeable noise only. Significance
does not distinguish blood flow from periodic illumination or correlated motion.

## Results

All 115 existing quantized controls were regenerated with identical input hashes.
The comparison adds screening to the previous protected decisions. It leaves
all earlier reports, candidate waveforms, frame support, filters, and motion
exclusions unchanged.

| Existing controls | POS, before → after | EfficientPhys, before → after |
|---|---:|---:|
| Correct pulse-present readings / 88 | 18 → 8 | 18 → 8 |
| False pulse-absent readings / 27 | 13 → 12 | 14 → 10 |

The remaining white-noise false readings in these fixtures are rejected. The
localized-light problem remains: periodic light can also reject the noise null.
These small counts do not establish a false-positive rate for webcam noise.

The 49 public windows retain the same 33 automatically contact-reference-valid
denominator. Both candidates fall from 33 to **27 scorable windows (81.8%)**.
Retained-set MAE is 1.697 BPM for POS and 1.669 for EfficientPhys; maxima are
4.527 and 4.345 BPM. No retained BPM or error changes. A smaller retained-set MAE
therefore reflects withdrawing windows, not more accurate estimates. Automatic
contact labels remain unreviewed and clock alignment remains assumed.

Four additional pulse-absent AR(1) controls use coefficients 0.9/0.99 and seeds
1009/1013. Two raw POS candidates occur; both are withheld (p=0.03 and 0.02).
The other two already lack candidates. Four fixtures do not validate the test
against general colored noise, which violates temporal exchangeability.

## Decision and reproduction

The loss of ten previously correct synthetic readings and six scorable public
windows outweighs the demonstrated benefit. This screen is rejected as a default
fix. No threshold was retuned after results, and no fresh-cohort inference, merge,
or camera-setting change was performed.

After running the previous [reference/validity study](REFERENCE_VALIDITY.md):

```bash
.venv/bin/python scripts/evaluate_noise_screen.py
.venv/bin/python -m pytest -q
```

The report is `outputs/noise-screen/summary.json`; it preserves all cases,
per-recording denominators, per-case retention, p-values, source/input hashes,
and correlated-noise controls. It does not run neural inference again: it uses
the exact previous neural candidates and an independent RGB observation.
For explicit library experiments only, `guarded_estimate(..., noise_screen=True)`
enables the additional withholding test. The default remains `False` and preserves
the previous behavior. Passing this test never establishes a physiological pulse.

Validation: 406 tests passed, one optional portrait test skipped; source and wheel
builds passed. Existing estimator defaults remain unchanged.
