# PulseTrace browser preview

From the PulseTrace repository root, start the local server:

```sh
python3 scripts/serve_browser.py
```

Open http://127.0.0.1:8765 and choose **Enable camera**. Allow browser access, center your face and select **Start recording**. The scan uses camera frames in memory and resets between recordings. The server serves files on the local machine. It does not receive camera frames. The first launch may download the pinned MediaPipe assets. Subsequent launches reuse them.

Blink once after starting, then hold still. The browser checks for a brief close and reopen of both eyes before showing a BPM. This helps reject photos and frozen frames, including a still image with changing illumination. Recorded video containing a blink can pass the check.

Around six seconds the app can show a whole-number estimate if it detects a blink and a usable rhythm. The app labels a preliminary estimate as early and keeps checking the signal. Early confirmation uses regional or green-channel evidence and two consistent analysis checks. The progress bar varies its pace and disappears as soon as a reading is available. If the first check finds no usable rhythm, it shows “Checking signal.” Once a value is available, the number stays visible through weak signal until a fresh estimate arrives or the user starts a new scan.

After the first confirmed reading, the app keeps displaying that BPM if a candidate differs by 8 BPM or more. It accepts the change after at least 3.5 seconds of consistent candidates and starts the rolling median at the new rate. Smaller updates continue through the rolling median of up to three confirmed readings.

Signal confidence describes spectral clarity and regional agreement. A raw score of 75 fills the rose confidence meter. The meter dips slightly once when a usable signal disappears and stays there during the gap. A weaker measured score can lower the displayed level gradually. Camera guidance continues to reflect current conditions. The underlying acceptance thresholds use the original scores.

Run the browser signal tests with `node --test tools/browser/signal.test.mjs`. The browser estimator and camera runtime are separate from the Python webcam CLI.

## Vercel deployment

Connect the repository to Vercel and track `codex/browser-preview` as the production branch. The repository's Vercel configuration builds a static `public` directory from the browser app and the pinned MediaPipe assets.

For a manual CLI deployment, export to an empty directory and deploy the export:

```sh
python3 scripts/serve_browser.py --export-static /tmp/pulsetrace-web
vercel deploy --prod --cwd /tmp/pulsetrace-web
```

The export includes the browser files, pinned MediaPipe assets, licenses, and camera permissions header. The hosted app processes camera frames in the browser. The recording archives are excluded from the export.

## First-reading replay

A matched-clock comparison replayed eight saved PulseTrace RGB archives through the original browser estimator and the first-reading update (`66b1bea`). The larger-face lane used the archived skin measurements. This isolates the estimator and excludes browser permission, model loading, and differences in the browser image sampler. The update displayed a first reading within 6.5 seconds in seven runs, compared with three with the prior confirmation-only update (`d383c20`) and zero with the original browser estimator. Five of those seven first readings were preliminary. At 176 of 178 original update points the update had a fresh confirmed reading within the previous six seconds, compared with 138 with the original browser estimator.

| Marked recording | Shared scored points | Earlier browser difference | Updated browser difference | Webcam difference |
|---|---:|---:|---:|---:|
| Manual 2 | 6 | 14.36 BPM | 9.14 BPM | 7.07 BPM |
| Manual 3 | 18 | 4.31 BPM | 0.94 BPM | 0.84 BPM |
| Manual 4 | 15 | 5.31 BPM | 1.70 BPM | 1.76 BPM |
| Public contact reference | 24 | 2.33 BPM | 1.85 BPM | 1.74 BPM |

Differences are mean absolute differences at original window checkpoints with a reference and an available value from all three methods. The marked references are human-entered taps. A separate Chrome check verified the camera flow with the public video. Six-second readings remain conditional on the strength and agreement of the camera signals.

## Live update replay

The previous and updated display rules were replayed on the same archived RGB samples from 19 recordings, including one public recording with a contact reference. The first estimate and its timing matched in every run. Both rules displayed a first estimate within 6.5 seconds in 15 recordings.

| Metric | Previous | With large-change hold |
|---|---:|---:|
| Display changes of 8 BPM or more | 34 | 22 |
| Checkpoints with a confirmed update in the preceding six seconds | 421 / 443 | 387 / 443 |
| Mean absolute difference at 93 shared reference checkpoints | 4.18 BPM | 2.64 BPM |

The reference comparison scores the displayed BPM, including any held values. Most of the improvement came from one manually marked recording. Mean absolute difference on the public contact-reference recording increased from 1.88 to 2.41 BPM. These development replays show the tradeoff between suppressing jumps and keeping the display current.
