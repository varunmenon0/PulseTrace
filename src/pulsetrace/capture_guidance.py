"""Camera feedback from capture and tracking observations."""
from collections import deque

import cv2
import numpy as np

CONFIG = dict(
    version=2, cheek_brightness_ratio=.65, motion_face_units=.05,
    motion_notice_seconds=1., minimum_eye_span_px=60.,
    observation_interval_seconds=.25, warning_delay_seconds=.75,
    dark_frame_luma=28., flat_frame_luma_spread=10.,
    dark_forehead_ratio=.55, minimum_frame_short_side=360,
    minimum_frame_long_side=480, minimum_sample_fps=15.,
    scope='Display guidance only; pulse estimates and measurement rules are unchanged',
)

MESSAGES = {
    'camera_obstructed': 'Camera may be blocked · check the lens',
    'poor_lighting': 'Poor lighting · add soft light in front of you',
    'forehead_obstructed': 'Forehead may be covered · clear hair or headwear',
    'low_webcam_resolution': 'Low webcam resolution · try a higher camera setting',
    'motion': 'Shaky video · hold still and face the camera',
    'weak_video': 'Weak video signal · hold still in even light',
    'face_not_tracked': 'Position one face in view',
    'uneven_light': 'Try more even light on both cheeks',
    'small_face': 'Move a little closer to the camera',
    'capture_stalled': 'Waiting for camera frames',
    None: 'Keep still in steady, diffuse light',
}


def observe_frame(bgr, raw_shape):
    """Measure brightness and contrast on a thumbnail, retaining numeric summaries."""
    thumbnail = cv2.resize(bgr, (32, 24), interpolation=cv2.INTER_AREA)
    luma = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2GRAY)
    low, midpoint, high = np.percentile(luma, (10, 50, 90))
    return dict(frame_size=[int(raw_shape[1]), int(raw_shape[0])],
                frame_luma=float(midpoint), frame_luma_spread=float(high-low))


class CaptureGuidance:
    def __init__(self):
        self.motion_until = -float('inf')
        self.recent_times = deque()
        self.warning = self.warning_since = None

    def update(self, sample):
        def valid(name):
            rgb = sample.rgb[name]
            return sample.pixels[name] > 0 and np.isfinite(rgb).all() and (rgb > 0).all()

        times = self.recent_times
        if sample.reset_reason is not None or (times and sample.time-times[-1] > .25):
            times.clear()
            self.warning = self.warning_since = None
        if sample.reset_reason is not None:
            self.motion_until = -float('inf')
        times.append(sample.time)
        while len(times) > 2 and sample.time-times[1] >= 1:
            times.popleft()
        span = sample.time-times[0]
        fps = (len(times)-1)/span if span >= 1 else None
        video = sample.video_observation or {}
        size = video.get('frame_size')
        brightness = video.get('frame_luma')
        spread = video.get('frame_luma_spread')
        low_resolution = size is not None and (
            min(size) < CONFIG['minimum_frame_short_side'] or max(size) < CONFIG['minimum_frame_long_side'])
        dark = brightness is not None and brightness < CONFIG['dark_frame_luma']

        cheeks = valid('left_cheek') and valid('right_cheek')
        ratio = forehead_ratio = None
        if cheeks:
            left, right = [float(np.mean(sample.rgb[n])) for n in ('left_cheek', 'right_cheek')]
            ratio = min(left, right)/max(left, right)
            if valid('forehead'):
                forehead_ratio = float(np.mean(sample.rgb['forehead']))/min(left, right)
        motions = [float(v[2]) for v in sample.geometry.values() if np.isfinite(v[2])]
        motion = max(motions) if motions else None
        scales = [float(v[4]) for v in sample.geometry.values() if np.isfinite(v[4]) and v[4] > 0]
        scale = float(np.median(scales)) if scales else None
        tracked = sum(valid(n) for n in sample.rgb) >= 2 and (
            sample.face_skin is None or sample.face_skin['status'] == 'available')
        if not tracked:
            self.motion_until = -float('inf')
        elif motion is not None and motion >= CONFIG['motion_face_units']:
            self.motion_until = sample.time+CONFIG['motion_notice_seconds']

        warning = None
        if not tracked and spread is not None and spread < CONFIG['flat_frame_luma_spread']:
            warning = 'camera_obstructed'
        elif dark:
            warning = 'poor_lighting'
        elif cheeks and ratio >= CONFIG['cheek_brightness_ratio'] and (
                forehead_ratio is None or forehead_ratio < CONFIG['dark_forehead_ratio']):
            warning = 'forehead_obstructed'
        elif low_resolution:
            warning = 'low_webcam_resolution'
        elif fps is not None and fps < CONFIG['minimum_sample_fps']:
            warning = 'weak_video'
        if warning != self.warning:
            self.warning, self.warning_since = warning, sample.time

        if warning and sample.time-self.warning_since >= CONFIG['warning_delay_seconds']:
            reason = warning
        elif not tracked:
            reason = 'face_not_tracked'
        elif sample.time < self.motion_until:
            reason = 'motion'
        elif ratio is not None and ratio < CONFIG['cheek_brightness_ratio']:
            reason = 'uneven_light'
        elif scale is not None and scale < CONFIG['minimum_eye_span_px']:
            reason = 'small_face'
        else:
            reason = None
        return dict(source_time_s=sample.time, reason=reason, message=MESSAGES[reason],
                    cheek_brightness_ratio=ratio, forehead_to_cheek_ratio=forehead_ratio,
                    motion_face_units=motion, eye_span_px=scale, sampled_fps=fps, **video)


def guidance_for_state(hint, state):
    """Show a weak signal hint once a measurement window has failed."""
    reason = None
    if state['status'] == 'capture_stalled':
        reason = 'capture_stalled'
    elif hint is not None and hint['reason'] is None:
        window = state.get('latest_window') or {}
        if state['status'] in ('unavailable', 'retained') and window.get('unavailable_reason') == 'spectral_rejection':
            reason = 'weak_video'
    if reason is None:
        return hint
    return dict(hint or {}, reason=reason, message=MESSAGES[reason])
