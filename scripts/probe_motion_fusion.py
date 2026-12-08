"""Offline comparison of regional motion correction, tracked skin and display confirmation."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import signal

from probe_rgb_leads import read_rows, stats
from pulsetrace.agreement import method_agreement
from pulsetrace.display_hold import HoldLastEstimate
from pulsetrace.signal import analyze
from pulsetrace.video import VideoReader
from record_validation_session import ClockedVideo, load_session

REGIONS = ("forehead", "left_cheek", "right_cheek")
MODES = ("baseline", "landmark_grid", "tracked_grid", "regional", "regional_motion", "tracked_motion")


def grid_samples(video, samples):
    """Compare the same small skin grids centered by landmarks or transported by optical flow."""
    frames = video.parent / "frames.jsonl"
    reader = ClockedVideo(video, load_session(video.parent)[1]) if frames.exists() else VideoReader(video)
    offsets = np.stack(np.meshgrid(np.linspace(-.12, .12, 7), np.linspace(-.08, .08, 5)), -1)
    offsets = offsets.reshape(1, -1, 2)
    previous = points = None
    counts = dict(tracked=0, reseeded=0)
    result = []
    background = []
    digest = hashlib.sha256()
    with reader:
        for frame, sample in zip(reader, samples, strict=True):
            if abs(frame.time - sample["time_s"]) > 1e-6:
                raise ValueError("Video/sample timestamps differ")
            digest.update(frame.index.to_bytes(8, "little"))
            digest.update(frame.bgr.tobytes())
            h, w = frame.bgr.shape[:2]
            corner = frame.bgr[int(.02*h):int(.14*h), int(.02*w):int(.14*w)]
            background.append(corner.mean(axis=(0, 1))[::-1])
            gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
            geom = np.array([sample["geometry"][k] for k in REGIONS], float)
            span = geom[0, 4]
            if not np.isfinite(geom[:, [0, 1, 4]]).all() or span <= 0:
                previous = points = None
                result.append(np.full((2, 3, 3), np.nan))
                continue
            nominal = (geom[:, None, :2] + span * offsets).astype("float32").reshape(-1, 1, 2)
            target = nominal.copy()
            if previous is not None and not sample["reset_reason"] and frame.time - last_time <= .25:
                forward, ok, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None)
                back, back_ok, _ = cv2.calcOpticalFlowPyrLK(gray, previous, forward, None)
                good = (ok & back_ok).ravel().astype(bool)
                good &= np.linalg.norm(back - points, axis=2).ravel() <= 1
                good &= np.linalg.norm(forward - nominal, axis=2).ravel() <= .10 * span
                target[good] = forward[good]
                counts["tracked"] += int(good.sum())
                counts["reseeded"] += int((~good).sum())
            else:
                counts["reseeded"] += len(nominal)
            values = []
            for positions in (nominal, target):
                xy = positions.reshape(3, -1, 2)
                sampled = cv2.remap(frame.bgr, xy, None, cv2.INTER_LINEAR)
                valid = ((xy >= 0) & (xy < [gray.shape[1]-1, gray.shape[0]-1])).all(axis=(1, 2))
                means = sampled.mean(axis=1)[:, ::-1]
                means[~valid] = np.nan
                values.append(means)
            result.append(values)
            previous, points, last_time = gray, target, frame.time
    return np.asarray(result), counts, np.asarray(background), digest.hexdigest()


def band_quality(wave, fs):
    freq, power = signal.welch(wave, fs, nperseg=min(len(wave), round(fs*10)), nfft=4*len(wave))
    band = (freq >= 40/60) & (freq <= 200/60)
    freq, power = freq[band], power[band]
    peak = freq[np.argmax(power)]
    near = (abs(freq-peak) <= .12) | (abs(freq-2*peak) <= .12)
    return peak*60, power[near].sum() / max(power.sum(), 1e-30)


def fuse(waves, fs):
    waves = np.asarray(waves)
    waves = waves / np.maximum(waves.std(axis=1, keepdims=True), 1e-12)
    quality = np.array([band_quality(w, fs)[1] for w in waves])
    weights = (quality / np.maximum(1-quality, .05))**2
    return np.average(waves, axis=0, weights=weights) if weights.any() else np.zeros(waves.shape[1])


def regional_candidates(time, rgb, geo, raw):
    if not np.isfinite(rgb).all() or np.any(rgb <= 0):
        return None, None
    parts = [analyze(time, region) for region in rgb.transpose(1, 0, 2)]
    waves = np.stack([r.pulse for r in parts])
    fs = parts[0].sample_rate
    combined = fuse(waves, fs)
    def estimate(wave):
        # Wave has already passed the production filter. Apply the shared trim and score once.
        return analyze(time, raw, _source=lambda v, f: wave, _postprocess=lambda v, f: wave).bpm
    original = estimate(combined)
    if not np.isfinite(geo).all() or np.any(geo[:, 2] <= 0):
        return original, None
    motion = np.column_stack((geo[:, :2] / geo[:, 2, None], np.log(geo[:, 2])))
    motion = np.stack([np.interp(parts[0].time, time, v) for v in motion.T], axis=1)
    sos = signal.butter(4, [40/60, 200/60], fs=fs, btype="bandpass", output="sos")
    motion = signal.sosfiltfilt(sos, signal.detrend(motion, axis=0), axis=0)
    if np.max(np.sqrt(np.mean(motion**2, axis=0))) < .002:
        return original, original
    design = np.column_stack((motion, np.gradient(motion[:, :2], axis=0)*fs/(2*np.pi*1.5)))
    gram = design.T @ design
    penalty = np.eye(5)*(.001*np.trace(gram)/5 + 1e-12)
    residual = waves.T - design @ np.linalg.solve(gram+penalty, design.T @ waves.T)
    corrected = fuse(residual.T, fs)
    rate, quality = band_quality(combined, fs)
    new_rate, new_quality = band_quality(corrected, fs)
    nuisance = motion[:, np.argmax(motion.std(axis=0))]
    motion_rate, _ = band_quality(nuisance, fs)
    near_motion = abs(rate-motion_rate) <= 3 and min(abs(rate-2*new_rate),abs(new_rate-2*rate)) > 3
    choose = new_quality >= .55 and (abs(rate-new_rate) <= 3 or new_quality >= quality or near_motion)
    return original, estimate(corrected) if choose else original


def run(folder, video):
    archive = folder / "capture"
    samples = read_rows(archive / "samples.jsonl", "sample")
    events = read_rows(archive / "stream.jsonl", "window")
    report = json.loads((folder / "comparison.json").read_text())
    refs = report["windows"]
    times = np.array([s["time_s"] for s in samples])
    grids, counts, background, digest = grid_samples(video, samples)
    if digest != report["capture"]["decoded_frames_sha256"]:
        raise ValueError("Decoded frames differ from baseline replay")
    displays = {name: HoldLastEstimate(6, confirmation_step=2) for name in MODES}
    rows = []
    for event, ref in zip(events, refs, strict=True):
        q = event["quality"]
        corner_bpm = None
        lo, hi = q["selected_support_start_s"], q["selected_support_end_s"]
        ix = np.flatnonzero((times >= lo) & (times <= hi)) if lo is not None else np.array([], int)
        assert hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest() == ref["selected_indices_sha256"]
        assert (event["start_s"], event["end_s"]) == (ref["start_s"], ref["end_s"])
        raw = np.array([samples[i]["face_skin"]["rgb"] for i in ix], float)
        values = dict.fromkeys(MODES)
        if len(ix) and np.isfinite(raw).all() and sum(q["usable_regions_on_selected_support"].values()) >= 2:
            corner_bpm = analyze(times[ix], background[ix]).bpm
            green = q["face_skin_green"]["bpm"]
            def accept(bpm):
                return bpm if method_agreement(green, bpm)["status"] != "method_disagreement" else None
            values["baseline"] = accept(analyze(times[ix], raw).bpm)
            if all(q["usable_regions_on_selected_support"].values()):
                rgb = np.array([[samples[i]["rgb"][k] for k in REGIONS] for i in ix], float)
                geo = np.array([samples[i]["geometry"]["forehead"] for i in ix],float)[:, [0,1,4]]
                plain, motion = regional_candidates(times[ix],rgb,geo,raw)
                values["regional"], values["regional_motion"] = accept(plain), accept(motion)
                for j, name in enumerate(("landmark_grid","tracked_grid")):
                    plain, motion = regional_candidates(times[ix], grids[ix,j], geo, raw)
                    values[name] = accept(plain)
                    if j:
                        values["tracked_motion"] = accept(motion)
        assert values["baseline"] == event["bpm"] == ref["outcomes"]["current_face_pos"]["bpm"]
        held = {}
        for name in MODES:
            bpm = values[name]
            row = dict(event, bpm=bpm)
            if name != "baseline":
                row["unavailable_reason"] = (None if bpm is not None else
                    event.get("unavailable_reason") or "spectral_rejection")
            state = dict(session=event["session"], latest_window=row, bpm=bpm,
                         status="estimate" if bpm is not None else "unavailable")
            display = displays[name].update(state, event["observed_at_s"])
            values[name+"_confirmed"] = display["bpm"] if display["status"] == "estimate" else None
            if display["status"] == "retained":
                held[name] = display["bpm"]
        rate = (ref["actual_reference"] or {}).get("bpm") if ref["nominal_reference"]["bpm"] is not None else None
        rows.append(dict(end=event["end_s"], reference=rate, estimates=values, retained=held, background_pos_bpm=corner_bpm))
    return dict(rows=rows, point_counts=counts, scores={k:stats(rows,k) for k in rows[0]["estimates"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    results = run(args.analysis,args.video)
    with args.output.open("x") as dest:
        json.dump(results,dest,indent=2,allow_nan=False)
