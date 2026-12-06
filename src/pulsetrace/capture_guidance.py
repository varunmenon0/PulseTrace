"""Capture suggestions from existing observations, separate from pulse decisions."""
import numpy as np

CONFIG=dict(version=1,cheek_brightness_ratio=.65,motion_face_units=.05,
    motion_notice_seconds=1.,minimum_eye_span_px=60.,
    scope='Display guidance only; does not select, reject or modify heart-rate estimates')


class CaptureGuidance:
    def __init__(self):self.motion_until=-float('inf')

    def update(self,sample):
        def valid(name):
            rgb=sample.rgb[name]
            return sample.pixels[name]>0 and np.isfinite(rgb).all() and (rgb>0).all()
        ratio=None
        if valid('left_cheek') and valid('right_cheek'):
            left,right=[float(np.mean(sample.rgb[n])) for n in ('left_cheek','right_cheek')]
            ratio=min(left,right)/max(left,right)
        motions=[float(v[2]) for v in sample.geometry.values() if np.isfinite(v[2])]
        motion=max(motions) if motions else None
        scales=[float(v[4]) for v in sample.geometry.values() if np.isfinite(v[4]) and v[4]>0]
        scale=float(np.median(scales)) if scales else None
        tracked=sum(valid(n) for n in sample.rgb)>=2 and (sample.face_skin is None or sample.face_skin['status']=='available')
        if not tracked:
            self.motion_until=-float('inf');reason='face_not_tracked';message='Position one face in view'
        else:
            if motion is not None and motion>=CONFIG['motion_face_units']:
                self.motion_until=sample.time+CONFIG['motion_notice_seconds']
            if sample.time<self.motion_until:reason='motion';message='Hold still and face the camera'
            elif ratio is not None and ratio<CONFIG['cheek_brightness_ratio']:
                reason='uneven_light';message='Try more even light on both cheeks'
            elif scale is not None and scale<CONFIG['minimum_eye_span_px']:
                reason='small_face';message='Move a little closer to the camera'
            else:reason=None;message='Keep still in steady, diffuse light'
        return dict(source_time_s=sample.time,reason=reason,message=message,
            cheek_brightness_ratio=ratio,motion_face_units=motion,eye_span_px=scale)
