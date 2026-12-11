# PulseTrace browser preview

From the PulseTrace repository root, start the local server:

```sh
python3 scripts/serve_browser.py
```

Open http://127.0.0.1:8765 and choose **Enable camera**. Allow browser access, center your face and select **Start recording**. The scan uses camera frames in memory and resets between recordings. The server serves files on the local machine. It does not receive camera frames. The first launch may download the pinned MediaPipe assets. Subsequent launches reuse them.

In favorable conditions the first whole-number estimate can appear around six seconds after starting. The early path requires agreement across three regions in two consecutive analysis checks. The app continues looking when the signal is weak. Once a value is available, the number stays visible through brief or sustained weak signal until a fresh estimate arrives or the user starts a new scan. Signal confidence describes spectral clarity and regional agreement.

Run the browser signal tests with `node --test tools/browser/signal.test.mjs`. The browser estimator and camera runtime are separate from the Python webcam CLI.
