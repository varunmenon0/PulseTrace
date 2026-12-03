"""Frozen research-only spectrum comparison; no live estimator selection."""
import numpy as np
from scipy import signal

from .signal import analyze

SPECTRA=('baseline','welch_two','dpss_three')


def welch_two(central,fs):
    length=2*len(central)//3
    return signal.welch(central,fs=fs,window='hann',nperseg=length,
                        noverlap=2*length-len(central),nfft=4*length)


def dpss_three(central,fs):
    tapers=signal.windows.dpss(len(central),NW=2,Kmax=3,sym=False,norm=2)
    powers=[]
    for taper in tapers:
        frequencies,power=signal.periodogram(central,fs=fs,window=taper,
            nfft=4*len(central),detrend='constant',scaling='density')
        powers.append(power)
    return frequencies,np.mean(powers,axis=0)


def analyze_spectrum(time,rgb,*,spectrum='baseline',method='pos',min_seconds=10.,min_peak_fraction=.35):
    if spectrum not in SPECTRA:raise ValueError('Unknown spectrum experiment')
    adapter=dict(baseline=None,welch_two=welch_two,dpss_three=dpss_three)[spectrum]
    return analyze(time,rgb,method=method,min_seconds=min_seconds,max_gap=.25,
                   min_peak_fraction=min_peak_fraction,_spectrum=adapter)


def spectrum_detail(result,spectrum):
    central=len(result.pulse)-2*int(result.sample_rate)
    if spectrum=='baseline':length=min(central,max(8,int(10*result.sample_rate)));overlap=length//2
    elif spectrum=='welch_two':length=2*central//3;overlap=2*length-central
    elif spectrum=='dpss_three':length=central;overlap=0
    else:raise ValueError('Unknown spectrum experiment')
    return dict(central_samples=central,segment_samples=length,
        periodograms=3 if spectrum=='dpss_three' else 1+(central-length)//(length-overlap),
        segment_seconds=length/result.sample_rate,frequency_grid_hz=float(result.frequencies[1]-result.frequencies[0]),
        dpss_half_bandwidth_hz=2*result.sample_rate/central if spectrum=='dpss_three' else None)
