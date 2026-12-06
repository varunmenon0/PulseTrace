# Camera preparation and rolling updates

This feature stays on `codex/rppg-recovery`; it is not merged into `main`.
It adds camera preparation and a two-second webcam refresh without changing
larger-face POS, the frequency band, filtering, motion exclusions, spectral cutoff
or method-agreement policy. More overlapping results are not independent trials
or evidence of improved accuracy.

## Try a 60-second session

From the repository root, use the installed environment and existing model:

```bash
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/pulsetrace webcam --model models/face_landmarker.task --seconds 60 \
  --output outputs/webcam-controls-1
```

Use a fresh output folder. Sit with one face clearly visible in steady, diffuse
room light. Keep your position and screen brightness fixed throughout the test;
avoid moving a flashlight during capture. If taking a manual pulse reference,
note when you counted and for how long so it can be compared with the same interval.

1. **Prepare:** keep your face visible for three uninterrupted seconds. Missing
   tracking, a capture gap or a camera-format change restarts that preparation.
2. **Check camera settings:** supported controls stop adjusting before lock is
   requested. Locked modes must read back correctly and remain settled for at
   least half a second. Verification waits at most two seconds after the request.
   If automatic adjustment does not settle within five extra seconds, measurement
   proceeds in automatic mode without requesting locks.
3. **Collect:** keep still for another 12.5 seconds. **Scan progress** describes
   preparation and first-window collection; it is not a confidence percentage.
   Reaching a completed analysis does not guarantee an accepted estimate.
4. **Read:** the display shows one estimated BPM and a separate red/yellow/green
   **Signal quality** percentage. Results refresh every two seconds, each using a
   full 12-second window. Existing rejection rules can still withhold a reading.
   During brief signal gaps the preview can show a gray **Last heart-rate estimate**
   with an **Updating** label and age, for at most six seconds after the last
   accepted result. This does not fill rejected measurement windows. Use
   `--hold-seconds 0` to disable this display behavior.

The preview identifies verified locks, partial support or unverified controls.
Press Q or Esc to finish early. After capture, inspect
`stream-summary.json` → `capture_timing.camera_controls` for per-control support,
requested and observed modes, and restoration outcome. `stream.jsonl` contains
camera-state changes; `samples.jsonl` contains only post-preparation measurements,
so saved-sample replay has the same measurement origin. No video is saved.

The prior automatic-camera settings and six-second schedule remain available:

```bash
.venv/bin/pulsetrace webcam --model models/face_landmarker.task --seconds 60 \
  --camera-controls off --prepare-seconds 0 --update-seconds 6 --hold-seconds 0 \
  --output outputs/webcam-controls-off-1
```

Keep preparation and the two-second cadence while disabling only the native
controls with `--camera-controls off`. `--prepare-seconds` accepts 0–30 seconds;
locking requires a positive preparation time. Archived replay restores the saved
cadence; `replay-samples --update-seconds 6` makes an explicit legacy comparison.

## Native control behavior

On macOS with OpenCV's AVFoundation backend, the adapter checks support for locked
exposure, white balance and focus independently. It acquires the device's
configuration lock only while setting modes, releases it immediately, and polls
mode readback during capture. Unsupported modes are never set. Successful setter
calls alone do not count as verified locks. If another process changes a mode,
the report stops claiming that all camera settings are locked. Original modes
are restored on exit, including error paths; restoration failures are logged
and camera release still runs. Numeric exposure/gain/temperature sliders are not
provided by this interface.

The adapter follows the selected OpenCV backend's video-plus-muxed device list,
sorted by unique ID. For multiple cameras, this mapping is enabled only with the
reviewed OpenCV 4.14 series; other versions explicitly fall back rather than risk
configuring another camera. Other operating systems/backends continue using
automatic settings. The macOS-only PyObjC dependency is installed with the project.

Readback verifies native mode state, not sensor exposure timestamps or constant
image brightness. Preparation frames are discarded before estimator input. Camera
hardware, lighting flicker, tracking and movement can still cause variability;
paired human-reference recordings remain necessary to assess accuracy.

## Implementation references

- [OpenCV 4.14 AVFoundation capture backend](https://github.com/opencv/opencv/blob/4.14.0/modules/videoio/src/cap_avfoundation_mac.mm):
  device ordering and the available OpenCV property setters. The native adapter
  supplies mode controls that this backend does not expose through `CAP_PROP`.
- [Apple: configuration locking](https://developer.apple.com/documentation/avfoundation/avcapturedevice/lockforconfiguration())
  and [exposure-mode support](https://developer.apple.com/documentation/avfoundation/avcapturedevice/isexposuremodesupported(_:)):
  capability checks, brief configuration ownership and native mode updates.
- [Bodly's public camera tool](https://bodly.app/tools/online-heart-rate-monitor):
  preparation, separate collection progress and rolling presentation informed
  this workflow. Its behavior is not an accuracy benchmark for PulseTrace.
