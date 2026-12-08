"""Compare crop, skin membership and landmark smoothing on archived frames."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from probe_browser_scan import QUALITY_MIN, estimate, scan
from probe_rgb_leads import read_rows, stats
from pulsetrace.contour_fallback import CONTOURS, contour_crop, contour_masks
from pulsetrace.regions import REGIONS, extract_regions
from pulsetrace.skin_screening import original_mask, pixel_selection
from pulsetrace.tracking import FaceTracker
from pulsetrace.video import VideoReader
from record_validation_session import ClockedVideo, load_session

LANES = ("baseline", "original_regions", "inset_integer", "native_crop", "crop", "skin", "cached_skin", "smoothed_skin",
         "edge_taper", "broad_regions", "broad_edge_taper", "broad_skin",
         "contours", "contours_screened", "contours_cached", "contours_smoothed")

ROLLING_LANES = ("original_regions", "edge_taper", "contours", "contours_cached", "contours_smoothed")



class LandmarkSmoother:
    def __init__(self):
        self.time = self.points = None

    def update(self, points, time):
        if points is None or self.time is None or time-self.time > .25:
            self.time, self.points = time, points
            return points
        if self.points is None:
            self.time, self.points = time, points
            return points
        dt = time-self.time
        speed = np.linalg.norm(points-self.points, axis=1)/dt
        eye_span = max(np.linalg.norm(points[33]-points[263]), 1)
        cutoff = 1 + 3*speed/eye_span
        alpha = -np.expm1(-2*np.pi*cutoff*dt)
        self.points = self.points + alpha[:, None]*(points-self.points)
        self.time = time
        return self.points


class CropSampler:
    def __init__(self, max_edge=192, *, contours=None):
        self.contours = contours
        self.max_edge = max_edge
        self.resized_frames = 0
        self.key = self.membership = None
        self.cache_hits = 0

    def sample(self, frame, points):
        empty = np.full((3, len(REGIONS), 3), np.nan)
        if points is None:
            self.key = self.membership = None
            return empty
        if self.contours is not None:
            data = contour_crop(frame, points)
            if data is None:
                self.key = self.membership = None
                return empty
            crop, vertices, key, resized = data
            self.resized_frames += resized
            rgb = crop.reshape(-1, 3)[:, ::-1]
            keep = pixel_selection(rgb)[-1]
            if key == self.key:
                self.cache_hits += 1
            else:
                masks = contour_masks(crop.shape[:2], vertices)
                self.key, self.membership = key, (masks, masks & keep)
            masks, cached = self.membership
            for i, selected in enumerate((masks, masks & keep, cached & (rgb.max(axis=1) <= 250))):
                for j, mask in enumerate(selected):
                    if mask.sum() >= 6:
                        empty[i, j] = rgb[mask].mean(axis=0)
            return empty
        groups = [points[list(indices)] for indices in REGIONS.values()]
        all_points = np.concatenate(groups)
        lo = np.floor(all_points.min(axis=0)).astype(int)-2
        hi = np.ceil(all_points.max(axis=0)).astype(int)+3
        if (lo < 0).any() or (hi > frame.shape[:2][::-1]).any():
            self.key = self.membership = None
            return empty
        extent = hi-lo
        size = np.maximum(1, np.round(extent*min(1, self.max_edge/max(extent))).astype(int))
        crop = frame[lo[1]:hi[1], lo[0]:hi[0]]
        if np.any(size != extent):
            self.resized_frames += 1
            crop = cv2.resize(crop, tuple(size), interpolation=cv2.INTER_AREA)
        rgb = crop.reshape(-1, 3)[:, ::-1]
        keep = pixel_selection(rgb)[-1]
        unclipped = rgb.max(axis=1) <= 250
        key = (tuple(lo), tuple(hi), tuple(size), tuple(np.rint(all_points).astype(int).ravel()))
        if key == self.key:
            self.cache_hits += 1
        else:
            masks = []
            for vertices in groups:
                vertices = np.rint((vertices-lo)*size/extent).astype(np.int32)
                mask = np.zeros(crop.shape[:2], np.uint8)
                cv2.fillConvexPoly(mask, cv2.convexHull(vertices), 1)
                masks.append(mask.ravel().astype(bool))
            geometry = np.array(masks)
            self.key, self.membership = key, (geometry, geometry & keep)
        geometry, cached = self.membership
        for i, masks in enumerate((geometry, geometry & keep, cached & unclipped)):
            for j, mask in enumerate(masks):
                if mask.sum() >= 6:
                    empty[i, j] = rgb[mask].mean(axis=0)
        return empty


def geometry_variants(frame, points):
    """Compare wider polygons and soft weights at the boundary on native pixels."""
    result = np.full((4, len(REGIONS), 3), np.nan)
    if points is None:
        return result
    face = original_mask(frame, points)
    if face is None:
        return result
    for index, indices in enumerate(REGIONS.values()):
        vertices = points[list(indices)]
        center = vertices.mean(axis=0)
        broad = center + 1.25*(vertices-center)
        lo = np.maximum(0, np.floor(broad.min(axis=0)).astype(int)-2)
        hi = np.minimum(frame.shape[:2][::-1], np.ceil(broad.max(axis=0)).astype(int)+3)
        x, y = lo
        width, height = hi-lo
        rgb = frame[y:y+height, x:x+width, ::-1].reshape(-1, 3)
        skin = pixel_selection(rgb)[-1]
        interior = face[y:y+height, x:x+width]
        masks = []
        for corners in (vertices, broad):
            raster = np.zeros((height, width), np.uint8)
            hull = cv2.convexHull(np.rint(corners-lo).astype(np.int32))
            cv2.fillConvexPoly(raster, hull, 1)
            masks.append(raster)
        compact, wider = masks
        wider &= interior
        compact_weight = cv2.distanceTransform(compact, cv2.DIST_L2, 3).clip(0, 3)/3
        broad_weight = cv2.distanceTransform(wider, cv2.DIST_L2, 3).clip(0, 3)/3
        weights = (compact_weight.ravel(), wider.ravel(), broad_weight.ravel(), wider.ravel() & skin)
        for lane, weight in enumerate(weights):
            if weight.sum() >= 6:
                result[lane, index] = np.average(rgb, axis=0, weights=weight)
    return result


# Symmetric eye, nose and temple anchors. Exclude jaw and lip motion.
MOTION_PAIRS = ((33, 263), (133, 362), (127, 356), (234, 454), (98, 327), (129, 358))


def multi_landmark_pose(points):
    if points is None:
        return np.full(3, np.nan)
    anchors = points[np.asarray(MOTION_PAIRS)]
    if not np.isfinite(anchors).all():
        return np.full(3, np.nan)
    center = np.median(anchors.mean(axis=1), axis=0)
    span = np.median(np.linalg.norm(anchors[:, 0]-anchors[:, 1], axis=1))
    return np.r_[center, span]


def sample_video(video, model, archive_samples, expected_digest):
    reader = ClockedVideo(video, load_session(video.parent)[1]) if (video.parent/"frames.jsonl").exists() else VideoReader(video)
    digest = hashlib.sha256()
    smoother = LandmarkSmoother()
    native_crop, crop, smooth_crop = CropSampler(max_edge=float("inf")), CropSampler(), CropSampler()
    contour_crop, contour_smooth = CropSampler(contours=CONTOURS), CropSampler(contours=CONTOURS)
    values, poses = [], []
    with reader, FaceTracker(model) as tracker:
        for frame, archived in zip(reader, archive_samples, strict=True):
            if abs(frame.time-archived["time_s"]) > 1e-6:
                raise ValueError("Video and archive timestamps differ")
            digest.update(frame.index.to_bytes(8, "little"))
            digest.update(frame.bgr.tobytes())
            points = tracker.detect(frame.bgr, frame.time)
            poses.append(multi_landmark_pose(points))
            if archived["reset_reason"]:
                smoother = LandmarkSmoother()
                native_crop.key = crop.key = smooth_crop.key = None
                contour_crop.key = contour_smooth.key = None
            smoothed = smoother.update(points, frame.time)
            raw = crop.sample(frame.bgr, points)
            smooth = smooth_crop.sample(frame.bgr, smoothed)[2]
            native = native_crop.sample(frame.bgr, points)[0]
            inset = np.full_like(native, np.nan)
            if points is not None:
                colors, _, _ = extract_regions(frame.bgr, points)
                inset = np.stack(list(colors.values()))
            shape_variants = geometry_variants(frame.bgr, points)
            contours = contour_crop.sample(frame.bgr, points)
            smooth_contours = contour_smooth.sample(frame.bgr, smoothed)[2]
            values.append(np.concatenate((inset[None], native[None], raw, smooth[None], shape_variants,
                                          contours, smooth_contours[None]), axis=0))
    if digest.hexdigest() != expected_digest:
        raise ValueError("Decoded frames differ from original analysis")
    return (np.stack(values), [crop.cache_hits, smooth_crop.cache_hits], crop.resized_frames,
            dict(cached_hits=contour_crop.cache_hits, smoothed_hits=contour_smooth.cache_hits,
                 resized=contour_crop.resized_frames, smoothed_resized=contour_smooth.resized_frames), np.stack(poses))


def run(folder, video, model):
    archive = folder/"capture"
    report = json.loads((folder/"comparison.json").read_text())
    expected_model = report.get("model_sha256") or report["identity"]["model_sha256"]
    if hashlib.sha256(model.read_bytes()).hexdigest() != expected_model:
        raise ValueError("Face tracking model differs from the original analysis")
    events = read_rows(archive/"stream.jsonl", "window")
    samples = read_rows(archive/"samples.jsonl", "sample")
    times = np.array([s["time_s"] for s in samples])
    original = np.array([[s["rgb"][name] for name in REGIONS] for s in samples], float)
    geometry = np.array([s["geometry"]["forehead"] for s in samples], float)[:, [0, 1, 4]]
    crops, hits, resized, contour_stats, poses = sample_video(video, model, samples, report["capture"]["decoded_frames_sha256"])
    values = np.concatenate((original[:, None], crops), axis=1)
    rolling = {name: scan(samples, regional_rgb=values[:, LANES.index(name)-1]) for name in ROLLING_LANES}
    contour_rgb = values[:, LANES.index("contours")-1]
    rolling["multi_landmark_motion"] = scan(samples, regional_rgb=contour_rgb, motion_geometry=poses)
    rows = []
    for event, ref in zip(events, report["windows"], strict=True):
        assert (event["start_s"], event["end_s"]) == (ref["start_s"], ref["end_s"])
        quality = event["quality"]
        start, stop = quality["selected_support_start_s"], quality["selected_support_end_s"]
        chosen = (times >= start) & (times <= stop) if start is not None else np.zeros(len(times), bool)
        assert hashlib.sha256(np.flatnonzero(chosen).astype("<i8").tobytes()).hexdigest() == ref["selected_indices_sha256"]
        estimates = dict.fromkeys(LANES)
        estimates["baseline"] = event["bpm"]
        if chosen.any() and all(quality["usable_regions_on_selected_support"].values()):
            for i, name in enumerate(LANES[1:]):
                rgb = values[chosen, i]
                if np.isfinite(rgb).all() and (rgb > 0).all():
                    result = estimate(times[chosen], rgb, geometry[chosen])
                    if result is not None and result[1] >= QUALITY_MIN:
                        estimates[name] = result[0]
        estimates["multi_landmark_motion"] = None
        if chosen.any() and all(quality["usable_regions_on_selected_support"].values()):
            rgb = contour_rgb[chosen]
            if np.isfinite(rgb).all() and (rgb > 0).all():
                result = estimate(times[chosen], rgb, poses[chosen])
                if result is not None and result[1] >= QUALITY_MIN:
                    estimates["multi_landmark_motion"] = result[0]
        end = event["end_s"]
        for name, updates in rolling.items():
            nearest = next((row for row in reversed(updates) if end-.51 < row["time_s"] <= end+1e-8), None)
            estimates[f"rolling_{name}"] = nearest["fresh_bpm"] if nearest is not None else None
        rows.append(dict(end=end, reference=ref["nominal_reference"]["bpm"], estimates=estimates))
    return dict(rows=rows, scores={name: stats(rows, name) for name in rows[0]["estimates"]},
                complete_frames=dict(zip(LANES[1:], np.isfinite(values).all(axis=(2, 3)).sum(axis=0).tolist())),
                cache_hits=hits, resized_frames=resized, contour_sampling=contour_stats,
                rolling=rolling, frames=len(samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/face_landmarker.task"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    result = run(args.analysis, args.video, args.model)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
