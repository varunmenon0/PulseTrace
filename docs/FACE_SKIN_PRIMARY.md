# Optional larger-face main estimate

On `codex/rppg-recovery`, `--primary-source face-skin` explicitly selects the
larger-face POS estimate for the main reading. The default remains `patches`.
This is an experimental estimator choice, not an established accuracy result.
Nothing is merged.

## Test with your camera

From the repository root:

```bash
.venv/bin/pulsetrace webcam --model models/face_landmarker.task --seconds 60 \
  --primary-source face-skin --capture-size 640 480 \
  --output outputs/webcam-face-primary-640-1
```

Keep your face in view in steady, diffuse light. The first window needs about
12.5 seconds; updates follow every six seconds. Use a new output directory.
The main label says **Heart rate · larger face**, with an experimental label
below. **Patch candidate** retains the original raw patch estimate for comparison;
it does not supply a fallback when the selected source is unavailable. No images
or video are saved. The larger-face RGB/geometry archive is recorded automatically;
`--face-skin-diagnostic` is not required with this mode.

Omit `--primary-source` or use `--primary-source patches` to restore the original
main estimate. Add `--face-skin-diagnostic` to that command to keep the larger-face
signal as a secondary comparison, as before. The option also works with recorded
video `replay`. Face-skin main mode requires `--method pos` (the default).

## Decisions and quality checks

The larger-face mask, POS extraction, 40–200 BPM band, 0.35 spectral cutoff,
12-second windows, six-second cadence, half-second motion lookahead and original
parent-region motion exclusions remain the same. At least two parent regions
must pass their quality gate. Every larger-face sample on the chosen support
must be available. There is no relaxed cutoff, automatic source selection,
patch fallback, expected-BPM prior, or smoothing of rejected windows.

The default `--agreement-policy flag` compares larger-face POS with **green from
the same larger-face RGB trace**, on the same selected interval and with the
same filtering and cutoff. A difference greater than the existing five-BPM
tolerance produces **Uncertain**, clears the displayed number and preserves the
raw POS candidate in the log. If either method has no candidate, the check reports
insufficient estimates; as in the original policy, this does not by itself reject
an otherwise available POS candidate. This behavior is explicitly logged.

The patch-mode POS/green check remains unchanged. The new mode does not reuse
patch agreement to certify a different region's signal. Both agreement checks
are engineering heuristics; neither establishes that a spectral peak is a pulse.

Lost face-skin tracking or a stalled camera clears the main reading. A completed
window can be unavailable because of motion, missing samples or a diffuse
spectrum. It never switches to the patch result to fill a gap.

## Replay and inspect

Replay a previous larger-face recording with the new selection:

```bash
.venv/bin/pulsetrace replay-samples outputs/webcam-face-skin-640-1/samples.jsonl \
  --primary-source face-skin --verify-batch \
  --output outputs/webcam-face-primary-640-1-replay
```

New archives store the selected source in `configuration.primary_source`.
Subsequent `replay-samples` restores it unless explicitly overridden. Archives
without the field retain the original patch default. Schema 1/2 archives cannot
recreate unrecorded larger-face pixels and reject this source before replay.

Window logs contain `quality.primary_source`, `face_skin_pos`, and, with flagging
enabled, `face_skin_green` and `method_agreement.source`. `patch_comparison`
preserves the original raw patch decision, while `pulse_methods` retains all
patch diagnostics. Main `support` is `face_skin` rather than patch names, and
its analysis interval records the actual larger-face analyzed support. With
flagging enabled, `raw_bpm` and `display_bpm` distinguish the candidate from the
display decision. Summary candidate counts and displayed counts are separate;
`face_skin_diagnostic.applied_to_primary` is true in the new mode.

Tests and `--verify-batch` check processing parity using the same samples.
Synthetic fixtures exercise source selection and abstention separately from
natural-video observations. A user-reported session average is a coarse reference;
overlapping windows are not independent validation measurements. No thresholds
are fitted to an expected resting heart rate. Personal recordings and reports
stay local and uncommitted.
