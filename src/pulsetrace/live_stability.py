"""Causal image/history presentation flags; never correct or synthesize a BPM.

Version-1 engineering settings are frozen in examples/live-stability/protocol.json.
These checks cannot distinguish a stable interferer from a human pulse.
"""
from collections import deque

import numpy as np


def configuration():
    return dict(version=1, bin_seconds=.5, completed_bins=4, max_relative_range=.05,
                luma_min=5, luma_max=250, history_limit=5, history_seconds=60,
                stale_seconds=24, floor_bpm=10, mad_factor=4.4478,
                confirmation_windows=2, evidence_seconds=12)


def observed_rgb(sample):
    from .regions import REGIONS
    tracked = sum(sample.pixels[n] > 0 and np.isfinite(sample.rgb[n]).all()
                  and (sample.rgb[n] > 0).all() for n in REGIONS) >= 2
    skin = sample.face_skin
    return skin['rgb'] if tracked and skin is not None and skin['status']=='available' else None


class PhotometricGuard:
    """Observe raw mean RGB without modifying the estimator's selected samples."""

    def __init__(self, max_samples=10000):
        self.max_samples = max_samples
        self.frames = deque(maxlen=max_samples)
        self.bins = deque(maxlen=4)
        self.values = deque(maxlen=max_samples)
        self.origin = self.index = self.last_time = None
        self.stable = False
        self.reason = 'image_initializing'
        self.epoch = 0
        self.valid = False

    def push(self, time, rgb):
        if not np.isfinite(time) or (self.last_time is not None and time <= self.last_time):
            raise ValueError('Photometric timestamps must be finite and increasing')
        gap = self.last_time is not None and time-self.last_time > .25
        self.last_time = time
        rgb = None if rgb is None else np.asarray(rgb, dtype=float)
        usable = rgb is not None and rgb.shape == (3,) and np.isfinite(rgb).all() and (rgb > 0).all() and (rgb <= 255).all()
        luma = float(rgb @ np.array([.213, .715, .072])) if usable else None
        rail = usable and (luma <= 5 or luma >= 250)
        was_stable = self.stable
        relative = None
        if gap or not usable or rail:
            if self.valid or gap:
                self.epoch += 1
            self.bins.clear()
            self.values.clear()
            self.origin = self.index = None
            self.valid = self.stable = False
            self.reason = 'image_near_rail' if rail else 'image_missing' if not usable else 'image_gap'
        else:
            self.valid = True
            if self.origin is None:
                self.origin, self.index = time, 0
            index = int(np.floor((time-self.origin)/.5+1e-9))
            if index != self.index:
                self.bins.append(np.median(np.asarray(self.values), axis=0))
                self.values.clear()
                self.index = index
            self.values.append(rgb.copy())
            self.stable = False
            self.reason = 'image_initializing'
            if len(self.bins) == 4:
                colors = np.vstack([*self.bins, rgb])
                relative = float(np.max(np.ptp(colors, axis=0)/np.median(colors, axis=0)))
                self.stable = relative <= .05
                self.reason = None if self.stable else 'image_changing'
            if was_stable and not self.stable:
                self.epoch += 1
        self.frames.append(dict(time_s=float(time), stable=self.stable, epoch=self.epoch,
                                reason=self.reason, relative_range=relative))
        # A window plus look-ahead and raw predecessor, with a hard sample cap too.
        while self.frames and self.frames[0]['time_s'] < time-13.5:
            self.frames.popleft()

    def window(self, start, end):
        chosen = [] if start is None or end is None else [f for f in self.frames if start <= f['time_s'] <= end]
        bad = [f for f in chosen if not f['stable'] or f['epoch'] != self.epoch]
        current = self.stable and (not chosen or chosen[-1]['epoch'] == self.epoch)
        stable = bool(chosen) and not bad and current
        ranges = [f['relative_range'] for f in chosen if f['relative_range'] is not None]
        return dict(status='stable' if stable else 'unstable', stable=stable, epoch=self.epoch,
                    selected_samples=len(chosen), unstable_samples=len(bad),
                    current_stable=self.stable,
                    reason=None if stable else (bad[0]['reason'] or 'image_interrupted') if bad
                        else self.reason or 'image_interrupted',
                    first_unstable_time_s=bad[0]['time_s'] if bad else None,
                    last_unstable_time_s=bad[-1]['time_s'] if bad else None,
                    max_relative_range=max(ranges) if ranges else None,
                    selected_support_start_s=start, selected_support_end_s=end)


def _separated(previous, current):
    # Twelve-second nominal supports, rather than treating six-second updates as
    # independent confirmations. This is not statistical independence of physiology.
    return current['start_s'] >= previous['end_s']-1e-9 and current['end_s']-previous['end_s'] >= 12-1e-9


class TemporalGuard:
    def __init__(self):
        self.reset()

    def reset(self):
        self.history = deque(maxlen=5)
        self.pending = None
        self.last_eligible = None

    def evaluate(self, bpm, start, end, *, eligible=True):
        stale = self.last_eligible is not None and end-self.last_eligible > 24+1e-9
        if stale:
            self.reset()
        while self.history and end-self.history[0]['end_s'] > 60+1e-9:
            self.history.popleft()
        if len(self.history) == 1:
            self.reset()
        values = [r['bpm'] for r in self.history]
        median = float(np.median(values)) if values else None
        mad = float(np.median(np.abs(np.asarray(values)-median))) if values else None
        threshold = max(10., 4.4478*mad) if mad is not None else 10.
        result = dict(status='not_evaluated', withheld=False, history_windows=len(values),
                      history_median_bpm=median, history_mad_bpm=mad, threshold_bpm=threshold,
                      difference_bpm=None if bpm is None or median is None else abs(float(bpm)-median),
                      history_end_s=[r['end_s'] for r in self.history], stale_history_reset=stale)
        if not eligible or bpm is None:
            self.pending = None
            return result
        if not np.isfinite(bpm) or not np.isfinite(start) or not np.isfinite(end) or end <= start:
            raise ValueError('Temporal evidence must have finite BPM and valid support')
        current = dict(start_s=float(start), end_s=float(end), bpm=float(bpm))
        self.last_eligible = float(end)
        if not values:
            if self.pending is None or abs(bpm-self.pending['bpm']) > 10:
                self.pending = current
            elif _separated(self.pending, current):
                self.history.extend([self.pending, current])
                self.pending = None
                return dict(result, status='initialized')
            return dict(result, status='initializing', withheld=True)
        if abs(bpm-median) <= threshold:
            self.pending = None
            if _separated(self.history[-1], current):
                self.history.append(current)
            return dict(result, status='consistent')
        same_side = self.pending is not None and (bpm-median)*(self.pending['bpm']-median) > 0
        if same_side and _separated(self.pending, current):
            self.history.clear()
            self.history.extend([self.pending, current])
            self.pending = None
            return dict(result, status='reacquired')
        if not same_side:
            self.pending = current
        return dict(result, status='deviation', withheld=True)


class StabilityGuard:
    def __init__(self, max_samples=10000):
        self.image = PhotometricGuard(max_samples)
        self.temporal = TemporalGuard()

    def push(self, time, rgb):
        epoch = self.image.epoch
        self.image.push(time, rgb)
        if self.image.epoch != epoch:
            self.temporal.reset()

    def evaluate(self, bpm, start, end, support_start, support_end, *, eligible):
        image = self.image.window(support_start, support_end)
        temporal = self.temporal.evaluate(bpm, start, end, eligible=eligible and image['stable'])
        reason = 'image_unstable' if not image['stable'] else 'stability_initializing' if temporal['status']=='initializing' \
            else 'temporal_deviation' if temporal['withheld'] else None
        return dict(policy='flag', version=1, withheld=reason is not None, reason=reason,
                    photometry=image, temporal=temporal,
                    validation_status='Experimental quality flag; temporal consistency is not pulse validation')
