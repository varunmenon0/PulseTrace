"""Optional withholding policy; passing these checks never proves a pulse."""
import numpy as np

from .lighting import build_reference,screen_candidate


def image_observation(frames):
    """Observe raw image changes before any normalization or neural inference.

    Global gain/offset fits are an ambiguity check, not a classifier. A skin-only
    light modulation can be observationally identical to a physiological pulse.
    """
    x=np.asarray(frames)
    if x.dtype!=np.uint8 or x.ndim!=4 or x.shape[1:]!=(72,72,3) or len(x)<2:
        return dict(status='image_input_unavailable',global_explained_fraction=None)
    if np.all(x==x[0]):return dict(status='static_input',global_explained_fraction=None)
    x=x.astype(float).reshape(len(x),-1,3)
    template=x[0]-x[0].mean(axis=0)
    means=x.mean(axis=1,keepdims=True)
    norm=np.sum(template**2,axis=0)
    gain=np.divide(np.sum((x-means)*template,axis=1),norm,
                   out=np.zeros((len(x),3)),where=norm>0)
    residual=x-(gain[:,None,:]*template+means)
    energy=float(np.sum((x-x.mean(axis=0))**2))
    unexplained=float(np.sum((residual-residual.mean(axis=0))**2))
    fraction=float(np.clip(1-unexplained/energy,0,1))
    return dict(status='global_color_ambiguity' if fraction>=.95 else 'image_variation_not_explained',
                global_explained_fraction=fraction)


def withhold(candidate,image,background):
    reference=screen_candidate(candidate,background)
    blocked=image['status']!='image_variation_not_explained'
    return dict(raw_bpm=candidate,bpm=None if blocked else reference['bpm'],
        status='no_candidate' if candidate is None else image['status'] if blocked else reference['status'],
        image=image,background=reference,
        interpretation='Passing observations do not validate a physiological pulse')


def guarded_estimate(time,frames,skin_rgb,background_rgb,*,quality_eligible,source='pos',backend=None,noise_screen=False):
    """Research-only completed-window estimate with no stale-value fallback.

    Caller must supply original quality eligibility and the same paired 30 Hz
    frames/measurements. No frames are persisted here. Unavailable input blocks
    inference; no synthetic reference or replacement frequency is introduced.
    """
    if source not in ('pos','efficientphys'):raise ValueError('Unknown guarded source')
    if not isinstance(quality_eligible,(bool,np.bool_)):raise ValueError('Explicit quality eligibility required')
    if not quality_eligible:return dict(raw_bpm=None,bpm=None,status='original_quality_exclusions')
    t,rgb=np.asarray(time,float),np.asarray(skin_rgb,float)
    if (t.ndim!=1 or len(t)<310 or len(t)%10 or rgb.shape!=(len(t),3) or np.asarray(frames).shape!=(len(t),72,72,3) or
        not np.isfinite(t).all() or not np.isfinite(rgb).all() or (rgb<=0).any() or
        not np.allclose(np.diff(t),1/30,rtol=0,atol=1e-8)):
        raise ValueError('Guarded estimator requires matching finite, contiguous 30 Hz window inputs')
    image=image_observation(frames)
    background=build_reference(t,background_rgb)
    if image['status']!='image_variation_not_explained' or background.status!='available':
        return dict(raw_bpm=None,bpm=None,status=image['status'] if image['status']!='image_variation_not_explained' else 'reference_unavailable',
                    image=image,reason=background.reason,inference_performed=False)
    from .recovery import score_waveform
    from .signal import pulse_source
    if source=='efficientphys':
        if backend is None:raise ValueError('Explicit optional model backend required')
        wave=backend.predict_window(frames)
    else:wave=pulse_source(rgb,30.,'pos')
    result=score_waveform(t,wave,derivative=source=='efficientphys')
    decision=dict(withhold(result.bpm,image,background),inference_performed=source=='efficientphys',
                  waveform_start_s=float(result.time[0]),waveform_end_s=float(result.time[-1]))
    if noise_screen:
        from .noise import prepare_noise_test,screen_noise
        observation=screen_noise(decision['bpm'],prepare_noise_test(t,rgb))
        decision['noise']=observation;decision['bpm']=observation['bpm']
        if observation['status']=='insufficient_rgb_periodicity':decision['status']=observation['status']
    return decision
