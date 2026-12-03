"""Same-frame larger-skin RGB and matched-window POS diagnostics; no images saved."""
import numpy as np

from .recovery import skin_mean
from .signal import analyze


def signal_quality(reading, status):
    """Percentage of pulse-band power around the POS peak, not accuracy probability.

    No stale score survives face loss, capture stall, or a withheld estimate.
    The score is observational and never changes a measurement decision.
    """
    result = dict(percent=None, metric='pos_peak_power_fraction', calibrated=False)
    if reading is None or status not in ('estimate', 'unavailable'):
        return result
    skin = reading.get('quality', {}).get('face_skin_pos', {})
    fraction = skin.get('peak_fraction')
    if status=='unavailable' and skin.get('reason')!='spectral_rejection':
        return result
    if fraction is not None and np.isfinite(fraction) and 0 <= fraction <= 1:
        result['percent'] = int(round(100*float(fraction)))
    return result


def sample_face_skin(bgr,points):
    reason=None
    if points is None:reason='face_not_tracked'
    elif np.asarray(points).shape!=(478,2):reason='invalid_face_geometry'
    if reason is None:
        rgb,pixels=skin_mean(bgr,points)
        if not pixels:reason='invalid_face_geometry'
        elif not np.isfinite(rgb).all() or (rgb<=0).any():reason='invalid_rgb'
    if reason:return dict(status='unavailable',reason=reason,rgb=np.full(3,np.nan),pixels=0)
    return dict(status='available',reason=None,rgb=rgb,pixels=pixels)


def compare_window(samples,row,*,min_peak_fraction=.35,window_policy='continuous',method='pos'):
    if method not in ('pos','green'):raise ValueError('Unknown face-skin method')
    result=dict(method='face_skin_'+method,status='unavailable',bpm=None,reason=None,
        validation_status='Experimental spectral candidate; not independent pulse validation',
        min_peak_fraction=min_peak_fraction)
    if sum(row['usable_regions'].values())<2:return dict(result,reason='original_quality_exclusions')
    if window_policy=='continuous':
        a,b=row['analysis_start_s'],row['analysis_end_s']
        chosen=[] if a is None else [s for s in samples if a<=s.time<=b]
    else:chosen=[s for s in samples if row['start_s']<=s.time<row['end_s']]
    if not chosen:return dict(result,reason='no_selected_support')
    result['selected_samples']=len(chosen)
    if any(s.face_skin is None or s.face_skin['status']!='available' for s in chosen):
        return dict(result,reason='missing_face_skin_samples')
    try:
        pulse=analyze([s.time for s in chosen],[s.face_skin['rgb'] for s in chosen],method=method,
            min_seconds=10. if window_policy=='continuous' else 11.9,min_peak_fraction=min_peak_fraction)
    except ValueError as exc:return dict(result,reason='analysis_unavailable',detail=str(exc))
    return dict(result,status='candidate' if pulse.bpm is not None else 'unavailable',bpm=pulse.bpm,
        reason=None if pulse.bpm is not None else 'spectral_rejection',peak_fraction=pulse.peak_fraction,
        analysis_start_s=float(pulse.time[0]),analysis_end_s=float(pulse.time[-1]),warnings=pulse.warnings)
