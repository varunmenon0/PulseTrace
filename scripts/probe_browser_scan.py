"""Replay a Bodly-inspired scan on saved PulseTrace RGB and geometry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from probe_rgb_leads import read_rows, stats
from pulsetrace.contour_fallback import QUALITY_MIN, estimate
from pulsetrace.regions import REGIONS

def scan(samples, *, regional_rgb=None, motion_geometry=None):
    times = np.array([s["time_s"] for s in samples])
    rgb = (np.array([[s["rgb"][name] for name in REGIONS] for s in samples], float)
           if regional_rgb is None else regional_rgb)
    geometry = (np.array([s["geometry"]["forehead"] for s in samples], float)[:, [0, 1, 4]]
                if motion_geometry is None else motion_geometry)
    valid = np.isfinite(rgb).all(axis=(1, 2)) & (rgb > 0).all(axis=(1, 2))
    previous_early = previous_regular = None
    updates = []
    votes = []
    last = None
    for end in np.arange(times[0]+3, times[-1], .5):
        seen = (times <= end) & (times > end-12)
        early = (end-times[0] <= 10) & seen & (times > end-4)
        fast = regular = None
        if early.any() and valid[early].all():
            fast = estimate(times[early], rgb[early], geometry[early], early=True)
        if end-times[0] >= 5 and seen.any() and valid[seen].mean() >= .7:
            chosen = seen & valid
            regular = estimate(times[chosen], rgb[chosen], geometry[chosen])
        fresh = None
        if fast is not None and previous_early is not None and abs(fast[0]-previous_early) <= 5:
            fresh = fast[0]
        previous_early = fast[0] if fast else None
        if regular is not None and (regular[1] >= QUALITY_MIN or (fast is not None and abs(fast[0]-regular[0]) <= 5)):
            candidate = regular[0]
            if previous_regular is not None and abs(candidate-previous_regular) <= 5:
                fresh = candidate
            previous_regular = candidate
        else:
            previous_regular = None
        elapsed = end - times[0]
        if elapsed >= 8 and abs((elapsed-8)/2 - round((elapsed-8)/2)) < 1e-6:
            segment = seen & valid & (times > end-8)
            if segment.sum() >= 2 and times[segment][-1]-times[segment][0] >= 7.5:
                vote = estimate(times[segment], rgb[segment], geometry[segment])
                if vote is not None:
                    votes.append(vote[0])
        if last is None and elapsed >= 30 and len(votes) >= 10 and regular is not None and regular[1] >= .30:
            center = float(np.median(votes))
            if np.mean(np.abs(np.asarray(votes)-center) <= 5) >= .6:
                fresh = center
        if not seen.any() or not valid[seen][-1] or end-times[seen][-1] > .25:
            last = previous_early = previous_regular = fresh = None
        if fresh is not None:
            last = (end, fresh)
        held = last[1] if fresh is None and last is not None and end-last[0] < 6 else None
        updates.append(dict(time_s=float(end), fresh_bpm=fresh, held_bpm=held))
    return updates


def run(folder):
    report = folder / "comparison.json"
    archive = folder / "capture" if report.exists() else folder
    events = read_rows(archive / "stream.jsonl", "window")
    samples = read_rows(archive / "samples.jsonl", "sample")
    refs = json.loads(report.read_text())["windows"] if report.exists() else [None]*len(events)
    updates = scan(samples)
    time = np.array([s["time_s"] for s in samples])
    rgb = np.array([[s["rgb"][name] for name in REGIONS] for s in samples], float)
    geometry = np.array([s["geometry"]["forehead"] for s in samples], float)[:, [0, 1, 4]]
    rows = []
    for event, ref in zip(events, refs, strict=True):
        end = event["end_s"]
        # Compare only fresh results at the original window endpoints.
        update = next((u for u in reversed(updates) if end-.51 < u["time_s"] <= end+1e-8), None)
        reference = None
        if ref is not None:
            assert (event["start_s"], end) == (ref["start_s"], ref["end_s"])
            reference = ref["nominal_reference"]["bpm"]
        quality = event["quality"]
        start, stop = quality["selected_support_start_s"], quality["selected_support_end_s"]
        fixed = None
        chosen = (time >= start) & (time <= stop) if start is not None else np.zeros(len(time), bool)
        if ref is not None:
            indices = np.flatnonzero(chosen).astype("<i8")
            assert hashlib.sha256(indices.tobytes()).hexdigest() == ref["selected_indices_sha256"]
        if chosen.any() and all(quality["usable_regions_on_selected_support"].values()):
            candidate = estimate(time[chosen], rgb[chosen], geometry[chosen])
            if candidate is not None and candidate[1] >= QUALITY_MIN:
                fixed = candidate[0]
        rows.append(dict(end=end, reference=reference, estimates={
            "baseline": event["bpm"], "fixed_support": fixed,
            "browser_scan": update["fresh_bpm"] if update is not None else None}))
    return dict(rows=rows, updates=updates,
                scores={name: stats(rows, name) for name in ("baseline", "fixed_support", "browser_scan")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    results = {folder.name: run(folder) for folder in args.folders}
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
