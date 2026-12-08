"""Optional contour estimates for weak larger-face windows."""
from collections import deque
from statistics import median

import cv2
import numpy as np
from scipy import signal

from .reference_sources import pos_sum_control
from .regions import REGIONS

# MediaPipe indices for the three anatomical contours in Bodly's public widget.
CONTOURS = (
    (69, 108, 151, 337, 299, 296, 336, 9, 107, 66),
    (116, 117, 118, 101, 36, 203, 206, 216, 192, 213, 147, 123),
    (345, 346, 347, 330, 266, 423, 426, 436, 416, 433, 376, 352),
)
FS = 30
QUALITY_MIN = .55


def spectral_peak(wave):
    if np.std(wave) < 1e-7:
        return None, 0.
    freq, power = signal.periodogram(wave, FS, window="hann", nfft=3000)
    band = (freq >= .7) & (freq <= 3.5)
    freq, power = freq[band], power[band]
    peak = power.argmax()
    near = (abs(freq-freq[peak]) <= .12) | (abs(freq-2*freq[peak]) <= .12)
    return float(60*freq[peak]), float(power[near].sum()/power.sum())


def filtered(values):
    sos = np.vstack((signal.butter(2, .7, 'highpass', fs=FS, output='sos'),
                     signal.butter(2, 3.5, 'lowpass', fs=FS, output='sos')))
    return signal.sosfiltfilt(sos, values, axis=0)


def combine(waves):
    normalized = waves / np.maximum(waves.std(axis=0), 1e-12)
    quality = np.array([spectral_peak(w)[1] for w in normalized.T])
    weights = (quality / np.maximum(1-quality, .05))**2
    return normalized @ (weights / weights.sum()) if weights.any() else np.zeros(len(waves))


def estimate(time, rgb, geometry, *, early=False):
    duration = time[-1] - time[0]
    if duration < (2.45 if early else 4.9) or np.max(np.diff(time)) > .25:
        return None
    grid = np.arange(time[0], time[-1] + 1e-9, 1/FS)
    traces = np.stack([np.stack([np.interp(grid, time, channel) for channel in region.T], axis=1)
                       for region in rgb.transpose(1, 0, 2)])
    waves = filtered(np.column_stack([pos_sum_control(region, FS) for region in traces]))
    scale = 3*1.4826*np.median(abs(waves), axis=0)
    waves = np.clip(waves, -scale, scale)
    bpm, quality = spectral_peak(combine(waves))
    if early:
        votes = [spectral_peak(wave)[0] for wave in waves.T]
        if bpm is None or any(vote is None for vote in votes) or np.ptp([*votes, bpm]) > 6:
            return None
        return bpm, quality
    if bpm is None:
        return None
    if duration >= 11.8 and np.isfinite(geometry).all() and (geometry[:, 2] > 0).all():
        trajectory = np.column_stack((geometry[:, :2] / np.median(geometry[:, 2]),
                                      np.log(geometry[:, 2])))
        motion = filtered(np.column_stack([np.interp(grid, time, channel) for channel in trajectory.T]))
        if np.max(np.sqrt(np.mean(motion**2, axis=0))) >= .002:
            design = np.column_stack((motion, np.gradient(motion[:, :2], axis=0)*FS/(2*np.pi*1.5)))
            gram = design.T @ design
            penalty = np.eye(5) * (.001*np.trace(gram)/5 + 1e-12)
            corrected = waves - design @ np.linalg.solve(gram+penalty, design.T @ waves)
            alternate, reliability = spectral_peak(combine(corrected))
            if alternate is not None and reliability >= QUALITY_MIN and (reliability >= quality or abs(alternate-bpm) <= 3):
                return alternate, reliability
    return bpm, quality


HISTORY_SECONDS = 12
MAX_DEVIATION_BPM = 5
MIN_PEAK_FRACTION = .55
VERSION = 1


def contour_crop(frame, points):
    if points is None:
        return None
    groups = [np.asarray(points)[list(group)] for group in CONTOURS]
    vertices = np.concatenate(groups)
    if not np.isfinite(vertices).all():
        return None
    low = np.floor(vertices.min(axis=0)).astype(int)-2
    high = np.ceil(vertices.max(axis=0)).astype(int)+3
    if (low < 0).any() or (high > frame.shape[:2][::-1]).any():
        return None
    extent = high-low
    size = np.maximum(1, np.round(extent*min(1, 192/max(extent))).astype(int))
    crop = frame[low[1]:high[1], low[0]:high[0]]
    resized = bool(np.any(size != extent))
    if resized:
        crop = cv2.resize(crop, tuple(size), interpolation=cv2.INTER_AREA)
    key = (tuple(low), tuple(high), tuple(size), tuple(np.rint(vertices).astype(int).ravel()))
    polygon = [np.rint((v-low)*size/extent).astype(np.int32) for v in groups]
    return crop, polygon, key, resized


def contour_masks(shape, polygons):
    masks = []
    for polygon in polygons:
        mask = np.zeros(shape, np.uint8)
        cv2.fillPoly(mask, [polygon], 1)
        masks.append(mask.ravel().astype(bool))
    return np.array(masks)


class ContourSampler:
    def __init__(self):
        self.key = self.masks = None

    def sample(self, frame, points):
        result = np.full((len(REGIONS), 3), np.nan)
        data = contour_crop(frame, points)
        if data is None:
            self.key = self.masks = None
            return result
        crop, polygons, key, _ = data
        if key != self.key:
            self.key, self.masks = key, contour_masks(crop.shape[:2], polygons)
        rgb = crop.reshape(-1, 3)[:, ::-1]
        for i, mask in enumerate(self.masks):
            if mask.sum() >= 6:
                result[i] = rgb[mask].mean(axis=0)
        return result


class ContourFallback:
    def __init__(self):
        self.history = deque(maxlen=3)

    def evaluate(self, end, samples, quality, primary_bpm, reason, primary_accepted):
        while self.history and end-self.history[0][0] > HISTORY_SECONDS:
            self.history.popleft()
        if primary_accepted:
            fraction = quality['face_skin_pos'].get('peak_fraction')
            if fraction is not None and fraction >= MIN_PEAK_FRACTION:
                self.history.append((end, primary_bpm))
        if reason != 'spectral_rejection':
            if reason in ('missing_face_skin_samples', 'original_quality_exclusions', 'no_selected_support'):
                self.history.clear()
            return None
        decision = dict(status='insufficient_history', bpm=None, peak_fraction=None, reference_bpm=None)
        if len(self.history) < 2:
            return decision
        reference = median(bpm for _, bpm in self.history)
        decision.update(status='insufficient_contour_support', reference_bpm=reference)
        start, stop = quality['selected_support_start_s'], quality['selected_support_end_s']
        if start is None or not all(quality['usable_regions_on_selected_support'].values()):
            return decision
        chosen = [sample for sample in samples if start <= sample.time <= stop]
        rgb = np.array([sample.contour_rgb for sample in chosen], float)
        if len(chosen) < 2 or not np.isfinite(rgb).all() or (rgb <= 0).any():
            return decision
        geometry = np.array([sample.geometry['forehead'] for sample in chosen])[:, [0, 1, 4]]
        candidate = estimate(np.array([sample.time for sample in chosen]), rgb, geometry)
        if candidate is None:
            return decision
        bpm, fraction = candidate
        decision.update(bpm=bpm, peak_fraction=fraction, status='weak_contour_signal')
        if fraction >= QUALITY_MIN:
            decision['status'] = 'accepted' if abs(bpm-reference) <= MAX_DEVIATION_BPM else 'outside_recent_rate'
        return decision
