# Lower-resolution camera capture

The recovery branch now defaults to a **640×480 capture request** for webcam
sessions. The same bound limits the image passed to both face tracking and
sampling. Estimator methods, thresholds, windows, timestamps, and motion rules
are unchanged. Nothing is merged.

The previous `webcam-face-skin-1` session delivered 1920×1080 frames at about
30 reads/second. Tracking and sampling averaged 53.8 ms per processed frame;
654 of 1,722 acquired frames were replaced before processing (38%). These are
observations from that session, not a general throughput benchmark or proof
that frame replacement caused its BPM errors.

## Run the next comparison

From the repository root:

```bash
.venv/bin/pulsetrace webcam --model models/face_landmarker.task --seconds 60 \
  --face-skin-diagnostic --capture-size 640 480 \
  --output outputs/webcam-face-skin-640-1
```

Keep the whole face in view, use steady light, and use a new output directory.
Both main and larger-face measurements remain available for comparison after
the first complete window. No images or video are saved. RGB/geometry archives
replay as before. The explicit size above documents the experiment; omitting
`--capture-size` uses the same 640×480 default.

To reproduce the previous acquisition behavior explicitly, use
`--native-resolution` instead of `--capture-size`. The two options are mutually
exclusive. A different bound such as `--capture-size 1280 720` is also supported.
Recorded-video replay is unchanged; these settings apply only to the webcam.

## Requested versus actual size

The backend receives width/height requests before frame acquisition. A successful
property setter does not prove that the camera honored the dimensions. If it
still delivers larger frames, processing downsizes them using area interpolation,
preserving aspect ratio and never upscaling. For example, ignored 1920×1080
capture with the 640×480 bound is processed at **640×360**, not stretched to 4:3.
A device already returning smaller frames keeps those dimensions.

Both estimators receive the same processed frame and landmarks. Preview geometry
uses that same coordinate system. Read-completion timestamps are assigned before
resizing and retained unchanged. A delivered format change resets the pulse
buffer even when downscaling would make both formats the same processing size.
No FPS, gain, white-balance or exposure property is set by this change.

The session/archive header records `capture_resolution`. Each capture-timing
snapshot and the final `stream-summary.json` include:

| Field | Meaning |
|---|---|
| `requested_capture_size` | Requested width and height; null for native mode |
| `resolution_request_accepted` | Setter acknowledgements, not measured dimensions |
| `latest_frame_shape` | Latest delivered camera height, width, channels |
| `latest_processing_frame_shape` | Latest tracked/sampled image dimensions |
| `software_resized_frames` | Processed frames requiring software downscaling |
| `observed_read_fps` | Measured host frame-read cadence |
| `replaced_unsampled_frames` | Acquired frames replaced before tracking/sampling |

`mean_tracking_and_sampling_s` now includes any software resize. The existing
sample-queue-drop count is separate from unsampled frame replacement; zero queue
drops does not mean every camera frame was analyzed.

## Validation and interpretation

Tests cover aspect preservation, no upscaling, unchanged native mode, rejected
dimensions before opening hardware, ignored backend requests, the exact same
processed image dimensions for tracker/sampler, unchanged capture timestamps,
format-change resets, release, and bounded queues. Driver acknowledgements and
actual shapes are deliberately separate. Tests use mocks, not the user's camera.

The next real session is needed to verify the device's actual dimensions and
whether sampling cadence, frame replacement, and reading availability improve.
Changing capture dimensions can also change image quality and the device's
chosen mode. Comparing separate sessions is an acquisition experiment, not a
matched-frame accuracy benchmark. An approximate manual BPM remains only a
session-level reference; no parameter is fitted to an expected heart rate.
