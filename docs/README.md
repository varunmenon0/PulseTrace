# PulseTrace documentation

Run the project using the [main README](../README.md). Commands in these guides
are run from the repository root. Historical findings retain their original
settings and results; see each protocol before comparing scores.

## Evaluation and reproduction

| Guide | Contents |
|---|---|
| [Real-video demonstration](PUBLIC_DEMONSTRATION.md) | Demo reproduction, selection rule, and frozen five-recording evaluation |
| [Real-video sampling and recovery](REAL_VIDEO_RECOVERY.md) | Paired sampling results and continuous-window analysis |
| [Controlled synthetic videos](CONTROLLED_VIDEO.md) | Known pulse fixtures and lighting challenges |
| [Windowed pulse tracking](PULSE_TRENDS.md) | Changing-rate signals and quality-gated trends |
| [Motion recovery](MOTION_RECOVERY.md) | Motion exclusions and recovery checks |
| [Face-loss recovery](TRACKING_LOSS.md) | Missing-face intervals and unavailable estimates |
| [Reference protocol](REFERENCE_PROTOCOL.md) | Reference provenance, clock offsets, and beat-time scoring |

## Development and design

- [Streaming prototype](STREAMING.md): branch-only replay engine and local webcam command.
- [Local browser preview](../tools/browser/README.md) with camera setup, face tracking, and signal confidence.
- [Larger-face camera comparison](FACE_SKIN_CAMERA.md): opt-in paired RGB capture, secondary preview, and exact diagnostic replay.
- [Larger-face main estimate](FACE_SKIN_PRIMARY.md): lean live default, single-BPM display, signal-quality percentage, and exact archive replay.
- [Spectral stability study](SPECTRAL_STABILITY.md): same-support averaging experiments, synthetic controls, and reasons to preserve live defaults.
- [Controlled flashlight comparison](FLASHLIGHT_COMPARISON.md): guided off/on/off captures, fixed settings, and aligned lighting/tracking audits.
- [Live stability research and experiment](LIVE_STABILITY.md): exposure and temporal-correction sources, optional causal flags, coverage losses, and replay instructions.
- [Camera resolution](CAMERA_RESOLUTION.md): 640×480 default, aspect-preserving fallback, delivered/processed dimensions, and capture timing.
- [Extraction experiments](EXTRACTION_EXPERIMENTS.md): fixed color-projection variants, paired synthetic results, and saved-session comparisons.
- [Published pipeline review](PIPELINE_REVIEW.md): pinned source comparison with rPPG-Toolbox, pyVHR, and iPhys.
- [Reference-source study](REFERENCE_SOURCES.md): waveform parity checks and matched-support POS/CHROM comparisons.
- [Live-estimator recovery plan](RECOVERY_PLAN.md): end-to-end implementation milestones and frozen accuracy/coverage gates.
- [Recovery benchmark and filtering](RECOVERY_RESULTS.md): optional neural adapter, paired filters, public-video results, artifact controls, and reference audit.
- [Contact references and withholding](REFERENCE_VALIDITY.md): independent beats, protected estimation API, global-color/background checks, and explicit failure cases.
- [Noise-null screen](NOISE_SCREEN.md): paired permutation-test experiment, rejected default, and valid-reading losses.
- [Spectral cutoff comparison](CONFIDENCE.md): 35%/30%/25% paired results and explicit webcam/replay settings.
- [Background-light reference](LIGHTING_REFERENCE.md): experimental candidate screening, paired controls, and reference failure modes.
- [Tracking observations](TRACKING_OBSERVATIONS.md): optional image-motion comparison and paired numeric diagnostic recording.
- [Diagnostics](DIAGNOSTICS.md): inspect signals, geometry, and quality decisions.
- [Demo design](DEMO_DESIGN.md): visual research and presentation choices.
- [Live-camera development](LIVE_CAMERA.md): accuracy, buffering, and timing requirements.
- [Research archive](archive/README.md): earlier experiments and validation history.

Protocols, source checksums, and measured results remain in
[`examples/`](../examples/). Some are used directly by tests and benchmark scripts.
Raw recordings and downloaded model files stay outside version control.
