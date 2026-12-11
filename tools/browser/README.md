# PulseTrace browser preview

From the PulseTrace repository root, start the local server:

```sh
python3 scripts/serve_browser.py
```

Open http://127.0.0.1:8765 and choose **Enable camera**. Allow browser access, center your face and select **Start recording**. The scan uses camera frames in memory and resets between recordings. The server serves files on the local machine. It does not receive camera frames. The first launch may download the pinned MediaPipe assets. Subsequent launches reuse them.

Around six seconds the app can show a whole-number estimate if it detects a usable rhythm. The app labels a preliminary estimate as early and keeps checking the signal. Early confirmation uses regional or green-channel evidence and two consistent analysis checks. The progress bar varies its pace and completes as soon as a reading is available. If the first check finds no usable rhythm, it shows “Checking signal.” Once a value is available, the number stays visible through weak signal until a fresh estimate arrives or the user starts a new scan.

Signal confidence describes spectral clarity and regional agreement. A raw score of 75 fills the neutral-gray confidence meter. The meter dips slightly once when a usable signal disappears and stays there during the gap. A weaker measured score can lower the displayed level gradually. Camera guidance continues to reflect current conditions. The underlying acceptance thresholds use the original scores.

Run the browser signal tests with `node --test tools/browser/signal.test.mjs`. The browser estimator and camera runtime are separate from the Python webcam CLI.

## First-reading replay

A matched-clock comparison replayed eight saved PulseTrace RGB archives through the original and current browser estimators. The larger-face lane used the archived skin measurements. This isolates the estimator and excludes browser permission, model loading, and differences in the browser image sampler. The current estimator displayed a first reading within 6.5 seconds in seven runs, compared with three with the prior confirmation-only update (`d383c20`) and zero with the original browser estimator. Five of those seven first readings were preliminary. The current estimator had a fresh confirmed reading within the previous six seconds at 176 of 178 original update points, compared with 138 with the original browser estimator.

| Marked recording | Shared scored points | Earlier browser difference | Updated browser difference | Webcam difference |
|---|---:|---:|---:|---:|
| Manual 2 | 6 | 14.36 BPM | 9.14 BPM | 7.07 BPM |
| Manual 3 | 18 | 4.31 BPM | 0.94 BPM | 0.84 BPM |
| Manual 4 | 15 | 5.31 BPM | 1.70 BPM | 1.76 BPM |
| Public contact reference | 24 | 2.33 BPM | 1.85 BPM | 1.74 BPM |

Differences are mean absolute differences at original window checkpoints with a reference and an available value from all three methods. The marked references are human-entered taps. A separate Chrome check verified the camera flow with the public video. Six-second readings remain conditional on the strength and agreement of the camera signals.
