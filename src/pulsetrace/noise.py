"""Optional exchangeable-noise null; significance is never pulse validation."""
import numpy as np
from scipy import signal


def prepare_noise_test(time,rgb):
    t,x=np.asarray(time,float),np.asarray(rgb,float)
    if (t.ndim!=1 or len(t)<310 or x.shape!=(len(t),3) or not np.isfinite(x).all() or
        (x<=0).any() or not np.isfinite(t).all() or not np.allclose(np.diff(t),1/30,atol=1e-8,rtol=0)):
        raise ValueError('Noise screen requires paired finite positive RGB on the shared 30 Hz grid')
    projection=x[:,1]/x[:,1].mean()-x[:,0]/x[:,0].mean()
    rng=np.random.default_rng(1009)
    batch=np.stack([projection]+[projection[rng.permutation(len(t))] for _ in range(99)])
    filtered=signal.sosfiltfilt(signal.butter(4,[40/60,200/60],fs=30,btype='bandpass',output='sos'),
                              signal.detrend(batch,axis=-1),axis=-1)
    central=filtered[:,30:-30];n=min(central.shape[1],300)
    f,p=signal.welch(central,fs=30,nperseg=n,nfft=4*n,axis=-1)
    band=(f>=40/60)&(f<=200/60);f,p=f[band],p[:,band]
    p=np.divide(p,p.sum(axis=1,keepdims=True),out=np.zeros_like(p),where=p.sum(axis=1,keepdims=True)>1e-30)
    # Sliding intervals cover all possible continuous candidate frequencies,
    # including candidates between FFT bins. No candidate selects a null peak.
    intervals=(f[None,:]>=f[:,None])&(f[None,:]<=f[:,None]+.3+1e-12)
    maxima=(p[1:]@intervals.T).max(axis=1)
    return dict(frequencies=f,power=p[0],null_maxima=maxima)


def screen_noise(candidate,test):
    if candidate is None:return dict(raw_bpm=None,bpm=None,status='no_candidate',p_value=None)
    if not np.isfinite(candidate) or not 40<=candidate<=200:raise ValueError('Candidate outside 40-200 BPM')
    fraction=float(test['power'][np.abs(test['frequencies']-candidate/60)<=.15+1e-12].sum())
    p=float((1+np.sum(test['null_maxima']>=fraction-1e-14))/100)
    return dict(raw_bpm=candidate,bpm=candidate if p<=.01 else None,
        status='white_noise_null_rejected' if p<=.01 else 'insufficient_rgb_periodicity',
        p_value=p,observed_fraction=fraction,
        interpretation='Exchangeability null only; colored noise and lighting can pass')
