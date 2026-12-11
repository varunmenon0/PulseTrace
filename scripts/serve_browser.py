"""Serve the local PulseTrace browser preview and its pinned camera model."""
import argparse
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import shutil
import tarfile
from urllib.parse import urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "tools/browser"
CACHE = ROOT / "outputs/browser-assets"
RUNTIME = "https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-0.10.21.tgz"
RUNTIME_SHA256 = "343736570f433c0100ffc360dbe70f09cc502a5fc573f5cd95954692edc9cfde"
MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
RUNTIME_FILES = (
    "vision_bundle.mjs",
    "wasm/vision_wasm_internal.js", "wasm/vision_wasm_internal.wasm",
    "wasm/vision_wasm_nosimd_internal.js", "wasm/vision_wasm_nosimd_internal.wasm",
)
APP_FILES = {"index.html", "app.mjs", "signal.mjs", "style.css"}


def download(url, checksum, from_file=None):
    if from_file is None:
        with urlopen(url, timeout=45) as response:
            data = response.read()
    else:
        data = from_file.read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"Unexpected checksum for {url}")
    return data


def prepare(runtime_archive):
    CACHE.mkdir(parents=True, exist_ok=True)
    vendor = CACHE / "vendor"
    if not all((vendor / name).is_file() for name in RUNTIME_FILES):
        data = download(RUNTIME, RUNTIME_SHA256, runtime_archive)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as package:
            for name in RUNTIME_FILES:
                target = vendor / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with package.extractfile("package/" + name) as source, target.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
    local_model = ROOT / "models/face_landmarker.task"
    model = local_model if local_model.is_file() else CACHE / "face_landmarker.task"
    if not model.exists():
        model.write_bytes(download(MODEL, MODEL_SHA256))
    elif hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError(f"Unexpected Face Landmarker model at {model}")
    return model


def browser_files(model):
    public_files = {"/" + name: APP / name for name in APP_FILES}
    public_files.update({"/vendor/" + name: CACHE / "vendor" / name for name in RUNTIME_FILES})
    public_files["/model/face_landmarker.task"] = model
    return public_files


def export_static(model, destination, include_vercel_config=True):
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("Choose an empty directory for the browser export.")
    for route, source in browser_files(model).items():
        target = destination / route.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    shutil.copyfile(ROOT / "LICENSE", destination / "LICENSE.txt")
    shutil.copyfile(ROOT / "licenses/MediaPipe-Apache-2.0.txt", destination / "vendor/LICENSE.txt")
    if not include_vercel_config:
        return
    config = {
        "framework": None,
        "headers": [{
            "source": "/(.*)",
            "headers": [
                {"key": "Permissions-Policy", "value": "camera=(self), microphone=()"},
            ],
        }],
    }
    (destination / "vercel.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def handler(model):
    public_files = browser_files(model)
    public_files["/"] = APP / "index.html"

    class BrowserHandler(SimpleHTTPRequestHandler):
        extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                          ".mjs": "text/javascript", ".wasm": "application/wasm"}

        def translate_path(self, path):
            return str(public_files.get(urlsplit(path).path, APP / ".not-served"))

        def end_headers(self):
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Permissions-Policy", "camera=(self), microphone=()")
            super().end_headers()

    return BrowserHandler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--runtime-archive", type=Path, help="Use a local copy of the pinned runtime archive")
    parser.add_argument("--export-static", type=Path, help="Export the browser app to an empty directory for Vercel")
    parser.add_argument("--assets-only", action="store_true", help="Omit Vercel config from the static output")
    args = parser.parse_args()
    model = prepare(args.runtime_archive)
    if args.export_static is not None:
        export_static(model, args.export_static, include_vercel_config=not args.assets_only)
        print(f"PulseTrace browser export at {args.export_static.resolve()}")
    else:
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler(model)) as server:
            print(f"PulseTrace browser preview at http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
