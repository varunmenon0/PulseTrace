# Optional image-motion and landmark observations

Use `--tracking-diagnostics` to compare movement measured from image texture with
movement of tracked facial landmarks. The observer does not change landmarks,
face sampling, motion gates, exclusions, or pulse estimates. It does not classify
tracking jitter or establish that a human pulse was measured.

This addresses a limitation of the previous webcam session: saved RGB averages
and region geometry showed tracking changes, but could not separate actual image
movement from landmark changes. Old recordings lack image-motion observations;
they cannot be reconstructed from RGB means.

## Measurement

The observer retains one previous grayscale image and its landmarks in bounded
working memory. The image's longest dimension is limited to 640 pixels. It saves
no frame images, feature coordinates, or full landmark arrays to disk.

Within each previous parent-region polygon, it selects up to 40 texture corners.
It uses [OpenCV's pyramidal Lucas–Kanade optical flow](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html)
in both directions, rejecting tracks with more than one reduced-image pixel of
forward/backward mismatch. A robust similarity transform accounts for translation,
rotation, and uniform scale. At least six supported tracks and 50% transform
inliers are required. These are fixed engineering settings, not accuracy-calibrated
thresholds. The saved header records settings and implementation checksum.

Each observed region reports three quantities, normalized by current eye-to-eye
distance in the reduced image:

- `image_displacement_face_units`: region-center movement predicted from tracked image texture.
- `landmark_displacement_face_units`: movement of the landmark region center.
- `landmark_image_residual_face_units`: distance between the landmark center and the image-based prediction.

It also reports feature/track/inlier counts and forward/backward error. Large
residuals can expose disagreement between image and landmark motion; they do not
prove that either measurement is correct. The observer is sensitive to lighting
changes, blur, nonrigid expressions, incorrect previous region placement, repeated
textures, and occlusion. Moving illumination can also defeat optical flow.

Missing faces, timestamp gaps over 0.25 seconds, resolution changes, invalid
geometry, flat images, and insufficient tracks are explicitly unavailable.
Unavailability must not be interpreted as zero movement. After a discontinuity,
comparisons restart with a new frame pair. The observer uses consecutive sampled
frames and their original timestamps, not a fabricated frame rate.

The optional work adds processing and file-I/O overhead. Acquisition remains
independent and bounded, so enabling it may replace more unsampled frames or
alter sampling intervals. Capture telemetry includes the added work. Same-frame
tests protect unchanged math; separate physical runs need not sample identical
camera frames. No processing-throughput or natural-camera accuracy benchmark is
claimed.

## Record a short diagnostic session

Use a fresh output folder, from the repository root:

```sh
.venv/bin/pulsetrace webcam --model models/face_landmarker.task --seconds 60 \
  --tracking-diagnostics --background-roi 0.02 0.02 0.12 0.12 \
  --output outputs/webcam-tracking-1
```

Check that the background box contains a stationary wall, with no skin or screen.
Keep lighting steady. For the first 20 seconds, keep your head still. Around
20–25 seconds, slowly turn your head a little and return to the starting position.
Then remain still until the recording stops. Note the approximate turn interval
and whether you were otherwise still. This is a tracking diagnostic procedure,
not a heart-rate accuracy test. A blank BPM display does not prevent observation
recording. Background recording is optional and independent of this flag.

`tracking.jsonl` contains a header and one numeric observation per consumed sample,
keyed by its source timestamp and predecessor timestamp. Its count matches
`samples.jsonl`; it does not change archive schema 1 or 2. These observations are
stored separately, not embedded in the RGB archive. The recording summary binds
the two files with checksums and counts observation statuses. A queue drop may
mean an observation's previous sampled frame is absent from the consumed archive;
the explicit predecessor time preserves that fact.

Omitting the flag retains the existing file set and behavior. The log saves only
samples consumed by the live loop, not every acquired frame. Previously saved
samples can still be replayed for face-estimate parity without these observations.

## Summarize without opening the camera

```sh
.venv/bin/python scripts/summarize_tracking.py \
  outputs/webcam-tracking-1/tracking.jsonl \
  --output outputs/webcam-tracking-1-report
```

The script verifies the completed-session checksums and exact consumed sample
timestamps before writing `tracking-summary.json`. It reports per-region coverage,
unavailable reasons, displacement/residual quantiles, and the largest residual
events. Missing observations remain missing, not zero-valued. The original logs
are preserved. This report neither assigns a motion-cause label nor scores pulse
accuracy. Keep the entire original session folder together.

Tests use controlled textured images with known translation, scale/rotation,
artificial landmark shifts on a static image, featureless frames, tracking loss,
and timing/format discontinuities. Mocked camera tests protect paired log export
and identical face-window decisions. These are synthetic engineering checks,
separate from MediaPipe and natural video validation.
