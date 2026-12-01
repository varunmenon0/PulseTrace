"""Independent source-stage adapters; not full upstream pipeline reproductions.

Pinned source references and deliberate guards/band adaptations are documented
in examples/extraction-experiments/reference-protocol.json and docs/REFERENCE_SOURCES.md.
No expected pulse rate enters these functions.
"""
import math
import numpy as np
from scipy import signal

from .signal import analyze, pulse_source
from .extraction_experiments import chrom_window


METHODS=('green','pos','pos_sum_control','pos_reference_source','chrom_window',
         'chrom_reference_source','chrom_sharedband_source')


def chrom_length(fs):
    length=math.ceil(1.6*fs)
    return length+length%2


def common_prefix_length(count,fs):
    length=chrom_length(fs)
    if count<length:raise ValueError('Too few samples for a complete short CHROM window')
    half=length//2
    return half*(1+(count-half)//half)


def pos_sum_control(rgb,fs):
    """Reverse only local overlap normalization, retaining local window coverage."""
    length=max(3,int(round(1.6*fs)))
    weights=np.convolve(np.ones(len(rgb)-length+1),np.ones(length))
    return pulse_source(rgb,fs,method='pos')*weights


def pos_reference_source(rgb,fs):
    length=math.ceil(1.6*fs)
    if len(rgb)<=length:raise ValueError('Too few samples for reference POS endpoint convention')
    output=np.zeros(len(rgb))
    # Match the upstream source's exclusive endpoint: final sample is not visited.
    for stop in range(length,len(rgb)):
        start=stop-length
        normalized=rgb[start:stop]/rgb[start:stop].mean(axis=0)
        a=normalized[:,1]-normalized[:,2]
        b=normalized[:,1]+normalized[:,2]-2*normalized[:,0]
        sa,sb=np.std(a),np.std(b)
        if sb<=1e-12:
            if sa<=1e-12:continue
            raise ValueError('Singular POS color axis')
        component=a+(sa/sb)*b
        output[start:stop]+=component-component.mean()
    return output


def _chrom_source(rgb,fs,band):
    length=chrom_length(fs);half=length//2
    count=common_prefix_length(len(rgb),fs)
    output=np.zeros(count)
    b,a=signal.butter(3,band,fs=fs,btype='bandpass')
    taper=np.hanning(length)
    for start in range(0,count-length+1,half):
        normalized=rgb[start:start+length]/rgb[start:start+length].mean(axis=0)
        x=3*normalized[:,0]-2*normalized[:,1]
        y=1.5*normalized[:,0]+normalized[:,1]-1.5*normalized[:,2]
        fx,fy=signal.filtfilt(b,a,x),signal.filtfilt(b,a,y)
        sx,sy=np.std(fx),np.std(fy)
        if sy<=1e-12:
            if sx<=1e-12:continue
            raise ValueError('Singular CHROM color axis')
        output[start:start+length]+=(fx-(sx/sy)*fy)*taper
    return output


def chrom_reference_source(rgb,fs):
    return _chrom_source(rgb,fs,(.7,2.5))


def chrom_sharedband_source(rgb,fs):
    return _chrom_source(rgb,fs,(40/60,200/60))


SOURCES=dict(pos_sum_control=pos_sum_control,pos_reference_source=pos_reference_source,
             chrom_window=chrom_window,chrom_reference_source=chrom_reference_source,
             chrom_sharedband_source=chrom_sharedband_source)


def analyze_reference(time,rgb,method,*,min_seconds=10.,max_gap=.25):
    if method not in METHODS:raise ValueError('Unknown reference comparison method')
    return analyze(time,rgb,method=method if method in ('green','pos') else 'pos',
        min_seconds=min_seconds,max_gap=max_gap,_source=SOURCES.get(method),_support=common_prefix_length)
