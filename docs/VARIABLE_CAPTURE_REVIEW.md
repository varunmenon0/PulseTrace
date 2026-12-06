# Variable-environment capture review

The original larger-face POS source remains the live default on
`codex/rppg-recovery`. This review adds capture guidance and a read-only browser
capability probe. No FPS, spectral threshold, motion exclusion or source-selection
rule changes. Nothing is merged into `main`.

## What the disturbed capture established

The original mask produced 15/37 new estimates, the fractional mask 14/37, and
the stabilized fractional mask 13/37 on identical frames and original support.
Six windows lacked sufficient clean motion support; thirteen original-mask
windows failed spectral concentration, and three were withheld by disagreement.
All original windows reproduced exactly and passed batch verification.

Host frame reads averaged 29.84 per second, while OpenCV's camera property
reported 15 FPS. Sensor timestamps and frame fingerprints were not saved, so
the discrepancy cannot establish the true exposure cadence or exclude repeated
sensor images. There were no sample-queue drops or timestamp resets; the
processing/sampling mean was about 19 milliseconds. These observations do not
establish a processing bottleneck. Higher actual frame rates remain a
hardware/lighting experiment, not an established remedy for this case.

One cheek's mean brightness was less than half the other's for much of the run.
The reported position/angle change coincided with a motion-affected interval;
optical flow also observed substantial movement. These observations are
consistent with combined photometric and motion interference. They do not
separate exact causes: full images, sensor exposure timing and a synchronized
pulse reference were not recorded. A session-average manual rate is not used
to select frequencies or rank alternatives.

## Bodly source comparison

The public [widget](https://bodly.app/_next/static/chunks/4028-72ec145f3488da73.js),
linked by the [tool page](https://bodly.app/tools/online-heart-rate-monitor), was
refetched on December 6, 2026. Its SHA256 is
`8a3a783ef743a3d582b61b7b43ba8958ddb1606a02efe779514e5a1b39213bd4`.
Public sources stay under ignored local outputs; none is imported or bundled.

| Stage | Observed client implementation |
|---|---|
| Execution | Browser-side landmark and pulse calculations; result-metadata analytics calls also appear |
| Capture | Requests 1280×720 at 30 FPS; retries 640×480 if delivered settings report below 24 FPS |
| Timing | Video-frame callbacks; skips duplicate frames; uniform 30 Hz interpolation |
| Tracking | One-face MediaPipe with GPU/CPU fallback; adaptive detection cadence; extra landmark smoothing |
| Sampling | Three skin-screened regions, clipped-pixel exclusion, cropped sampling at up to 192 pixels |
| Signal | POS, motion-reference projection, quality-weighted region fusion |
| Presentation | Repeated-candidate checks, retained numbers, setup and uneven-light prompts |
| Controls | Conditional zoom, exposure-compensation and manual-mode requests; failures caught; no lock readback verification found |

This is a static source audit, not a reproduction, camera test, accuracy result
or network privacy audit. An animated face mesh is not evidence that captured
RGB was geometrically stabilized. Camera capabilities on this Mac still require
direct browser measurement.

## Changes made now

The preview uses existing cheek RGB and geometry to show actionable guidance:
more even light on both cheeks, holding still, positioning one face, or moving
closer when the eye span is small. Relative brightness is used instead of an
absolute skin-brightness threshold. Motion notices use the existing 0.05
face-unit threshold and persist for one second. The 0.65 cheek ratio and
60-pixel eye-span hints are engineering guidance, not pulse-validity criteria.
They do not block preparation, reject readings or modify BPM/quality values.
Guidance configuration and state changes are logged separately from windows.

A fixed offline motion-projection sensitivity check kept original RGB support,
filters, thresholds and the green check. It increased the disturbed session's
available count but reduced availability across the five earlier recordings.
It also retained substantial candidate excursions. It is not promoted. This
limited replay used archived parent-center/scale observations; it is not a
reimplementation of the reviewed browser pipeline or a reference-backed
accuracy comparison.

## Browser camera check

The current AVFoundation capture reports all three manual-mode controls
unsupported. A different browser API may expose different controls. According
to [MDN](https://developer.mozilla.org/en-US/docs/Web/API/MediaStreamTrack/getCapabilities),
capabilities describe what a track reports it can support; they do not verify
that a requested setting was applied.

```bash
.venv/bin/python scripts/check_browser_camera.py
```

Open `http://localhost:8765` in the same browser used for the comparison app.
Click **Start camera**, keep the page visible for ten seconds, then **Copy report**.
Use **Stop camera** afterward; Ctrl+C stops the local server. The page requests
1280×720/30 FPS, reports actual settings and delivered video cadence, and lists
advertised exposure/white-balance/focus/zoom controls. Null means unreported.
It does not change modes, lock the camera, estimate a pulse or transmit frames.
The server binds only to loopback and serves a dedicated diagnostic directory.

The optional `node tools/camera-probe/probe.test.cjs` checks lifecycle cleanup,
pending-permission cancellation, field reporting and FPS calculations with
mocked devices. This is separate from a real browser/hardware check.

## Next algorithmic comparisons

Treat camera controls as supported only after capability and readback evidence.
Compare native-detail framing, skin/glare screening and regional robustness
separately on paired source frames. Digital enlargement does not create new
source samples; image warping/resampling changes how colors are combined, so a
stabilized preview alone cannot establish improved rPPG. Keep the current mask
until a candidate improves both availability and independently measured errors
without losing existing useful results. More retained displays do not count as
new measurements.
