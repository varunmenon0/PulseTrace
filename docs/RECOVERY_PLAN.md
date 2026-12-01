# Live-estimator recovery plan

Decision, December 1, 2026: build and validate an end-to-end face-video estimator
path. Keep the existing twelve-patch engine as the frozen comparison baseline.
Do not promote another threshold adjustment or method variant based on how many
numbers it returns in an unreferenced webcam session.

The first offline implementation milestone is now complete on the separate
`codex/rppg-recovery` branch. EfficientPhys was installed in an optional runtime,
checked against pinned preprocessing, and executed on the five-recording public
regression cohort. See the [results and reproduction guide](RECOVERY_RESULTS.md).
Neither candidate passed the frozen promotion gates. The fresh cohort remains
unevaluated; live defaults and `main` remain unchanged.

## Evidence behind the decision

- Source-fidelity checks passed, but changing POS overlap handling did not
  improve availability in the latest session. See the
  [reference-source study](REFERENCE_SOURCES.md).
- That session had six quality-eligible windows, five POS support/consensus
  failures, and one unverified estimate. Tracking contributes to some failures;
  it does not explain all missing estimates.
- An exploratory replay using the original support, filters and exclusions
  returned five pooled-parent POS candidates out of eight windows, versus one
  three-parent POS vote and one original twelve-patch estimate. Pooled POS and
  green candidates could also agree around 48 BPM in the final window. There is
  no synchronized reference to decide whether any of those candidates is correct.
  Pooling alone is therefore not a validated fix. Detailed results remain private
  in `outputs/recovery-audit/pooling-check.json`.
- The earlier five-recording public regression cohort yielded 42/49 estimates
  with three parents versus 34/49 with twelve patches. Scorable device-label
  differences were 4.059 and 3.959 BPM MAE, respectively, with maximum differences
  around 15 BPM for both. More patches were not established as superior.
  See the [frozen evaluation](PUBLIC_DEMONSTRATION.md).
- RGB-only controls show that lighting can produce accepted, agreeing spectral
  candidates. Source correctness and agreement are insufficient accuracy evidence.

These observations identify the next engineering direction; they do not prove
that small patches are the sole cause or that a neural model will solve it.

## Target estimator path

1. **Preserve a coherent face-video input in memory.** Keep read timestamps,
   face identity/loss checks, gap handling, and bounded acquisition. Provide
   model-sized face crops alongside a larger skin-region RGB baseline. Keep the
   twelve patches for comparison and diagnostics. Do not reconstruct image inputs
   from saved averages, synthesize missing motion, or silently fill long gaps.
   Personal camera images stay memory-only by default.
2. **Compare two end-to-end candidates.** First candidate: rPPG-Toolbox
   EfficientPhys with its PURE-trained checkpoint, tested on UBFC-rPPG.
   Classical comparator: POS over a larger face-skin support. Both consume the
   same decoded frames. Learned input cropping and classical skin averaging are
   separate preprocessing choices and must be reported as such. A model remains
   a candidate until it passes the frozen gates; complexity alone is no advantage.
3. **Choose a fixed primary estimator before testing on the user's next session.**
   Regions become diagnostic/quality evidence rather than twelve independent
   BPM guesses that must form a majority. No per-window switching toward an
   expected rate. Preserve explicit unavailable states, stale-reading clearing,
   and timestamps. Any replacement validity policy needs its own control tests.
4. **Integrate the selected estimator into the camera runner, then the app.**
   Run inference outside acquisition with bounded pending work. Publish measured
   latency and sample loss on this Mac before choosing update cadence or a browser
   runtime. Do not claim real-time performance from model names or synthetic tests.

## First implementation milestone: offline reference benchmark

Build a local optional backend and benchmark runner before another personal
camera test. Use an isolated optional PyTorch environment; the classical CLI
should not acquire a mandatory neural-model
dependency. No personal frames are uploaded to an external inference service.

Pin the Toolbox source revision, model implementation, checkpoint bytes,
preprocessing configuration, and data checksums before scoring. Preserve upstream
notices when using its runtime code. The inspected configuration uses 30 FPS,
72×72 RGB crops, standardized input, 180-frame chunks, and frame depth 10.
Its trainer appends a frame because the model takes a temporal difference.
These are contracts to reproduce, not suggestions to approximate casually.

The loader standardizes video before chunking. Full-video statistics are not
available to a live camera. First reproduce the native offline path; then evaluate
a causal streaming-normalization/cropping adaptation separately on public-video
replay. Do not use future video statistics to claim streaming accuracy.

Primary sources, pinned to the reviewed revision:

- [Inference configuration](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/configs/infer_configs/PURE_UBFC-rPPG_EFFICIENTPHYS.yaml)
- [Model implementation](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/neural_methods/model/EfficientPhys.py)
- [Inference trainer](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/neural_methods/trainer/EfficientPhysTrainer.py)
- [Loader and normalization](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/dataset/data_loader/BaseLoader.py)
- [Published model/checkpoint collection](https://github.com/ubicomplab/rPPG-Toolbox/tree/b7500b848f84ad7f86e277b4612563b69f4f88f9/final_model_release)

## Validation and promotion gates

The [frozen gate specification](../examples/extraction-experiments/recovery-gates.json)
sets engineering targets before candidate predictions are inspected. They are
not clinical accuracy standards or a guarantee of success.

- Start with the existing five-public-recording cohort as a regression check.
  It is development data, not a new holdout.
- Then use the next five available numerically ordered UBFC directory IDs after
  25, selected and recorded from directory availability before inference. Do not
  replace failed acquisitions or unfavorable recordings. A PURE-trained model
  avoids training on UBFC, but does not establish cross-dataset generalization
  beyond the tested data.
- For matched primary comparisons, use the same source frames, 12-second windows,
  original motion exclusions, reference-validity rules and final HR evaluation.
  Account explicitly for derivative model outputs. Report native upstream
  preprocessing/evaluation separately. Longer windows, altered masks, or a new
  gate are separate ablations with shared inputs, not hidden baseline changes.
- Require at least 80% coverage of reference-valid windows, pooled and per
  recording; accepted-set MAE at most 5 BPM; and no accepted error above 10 BPM.
  Report all nominal windows, reference-invalid windows, abstentions, failures,
  common-window error and largest errors. Coverage cannot be improved by hiding
  rejected windows or redefining eligibility after seeing predictions.
- Compare native offline and causal replay behavior. Reject an integration that
  passes only through future data, stale estimates, or discarded difficult clips.
- Flat/no-face controls must remain unavailable. Periodic-light controls must be
  tested and reported independently; accepting an artifact as pulse blocks
  promotion of the proposed validity policy. This is not a liveness/deepfake test.
- Finally, test the selected, frozen pipeline once on the user's setup with a
  simultaneous independent pulse reference. A manual count can check an interval
  average with timing uncertainty; it cannot establish per-window accuracy.

If neither candidate passes, do not change the release gates to declare success.
Use the labeled failures to decide whether acquisition, preprocessing, model,
or validity policy needs changing, then freeze a new development experiment and
keep a separate evaluation cohort.

## Immediate scope

The optional offline adapter, parity check, completed-window replay, and labeled
regression benchmark are implemented. Existing private RGB archives also replay
identically under the original filter, with other filters compared separately.
They cannot supply the spatial video input required by the neural candidate.
The next experiment must address reference validity and artifact rejection before
a camera default changes. Work continues on `codex/rppg-recovery`; do not merge.
