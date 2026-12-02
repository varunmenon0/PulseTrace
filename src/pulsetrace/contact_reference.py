"""Automatic contact-only beat audit; never a reviewed or camera-fitted label.

Elgendi et al. (2013), doi:10.1371/journal.pone.0076585. Detector conventions
adapt NeuroKit2 v0.2.12 (Dominique Makowski; MIT, licenses/NeuroKit-MIT.txt),
with checksum-pinned parity checks and no runtime NeuroKit dependency.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage,signal

from .peak_reference import window_rate
from .recovery import score_waveform


def clean_contact(wave,fs=60.):
    return signal.sosfiltfilt(signal.butter(2,[.5,8],fs=fs,btype='bandpass',output='sos'),wave)


def elgendi_peaks(cleaned,fs=60.):
    """Positive squared PPG, two moving averages, then prominent wave maxima."""
    x=np.asarray(cleaned,float)
    if x.ndim!=1 or not np.isfinite(x).all() or len(x)<2:
        raise ValueError('Need a finite contact waveform')
    squared=np.maximum(x,0)**2
    short=int(np.rint(.111*fs));long=int(np.rint(.667*fs))
    if short<1 or long>len(x):return np.array([],dtype=int)
    short_mean=ndimage.uniform_filter1d(squared,short,mode='nearest')
    threshold=ndimage.uniform_filter1d(squared,long,mode='nearest')+.02*squared.mean()
    above=short_mean>threshold
    starts=np.flatnonzero(~above[:-1]&above[1:])
    if not len(starts):return np.array([],dtype=int)
    ends=np.flatnonzero(above[:-1]&~above[1:]);ends=ends[ends>starts[0]]
    peaks=[];last=0
    for start,end in zip(starts,ends):
        if end-start<short:continue
        local,properties=signal.find_peaks(x[start:end],prominence=(None,None))
        if not len(local):continue
        peak=int(start+local[np.argmax(properties['prominences'])])
        if peak-last>int(np.rint(.3*fs)):peaks.append(peak);last=peak
    return np.asarray(peaks,dtype=int)


@dataclass
class ContactSegment:
    time: np.ndarray
    waveform: np.ndarray
    cleaned: np.ndarray
    beats: np.ndarray


def contact_segments(time,wave):
    t,x=np.asarray(time,float),np.asarray(wave,float)
    if t.ndim!=1 or x.shape!=t.shape or len(t)<2 or not np.isfinite(t).all() or not np.isfinite(x).all() or (np.diff(t)<=0).any():
        raise ValueError('Need finite contact samples with strictly increasing timestamps')
    segments=[]
    for indices in np.split(np.arange(len(t)),np.flatnonzero(np.diff(t)>.25)+1):
        a,b=t[indices[0]],t[indices[-1]]
        if b-a<10:continue
        grid=a+np.arange(int(np.floor((b-a)*60))+1)/60
        values=np.interp(grid,t[indices],x[indices]);cleaned=clean_contact(values)
        peaks=elgendi_peaks(cleaned)
        beats=grid[peaks];beats=beats[(beats>=grid[0]+1)&(beats<=grid[-1]-1)]
        segments.append(ContactSegment(grid,values,cleaned,beats))
    return segments


def automatic_reference(segments,start,end):
    """Strict bracketing/interval/gap checks, with no camera value as input."""
    result=dict(bpm=None,warning=None,beat_bpm=None,spectral_bpm=None,overlapping_intervals=0)
    if start is None or end is None or not np.isfinite([start,end]).all() or end-start<10:
        return dict(result,warning='No complete ten-second reference support')
    segment=next((s for s in segments if s.time[0]<=start and end<=s.time[-1]),None)
    if segment is None:return dict(result,warning='Reference window crosses a gap or uncovered edge')
    if len(segment.beats)<2:return dict(result,warning='No contact beats')
    rate=window_rate(segment.beats,start,end,reference_offset=0.)
    if rate['bpm'] is None:return dict(result,warning=rate['warning'])
    count=int(np.sum((segment.beats[:-1]<end)&(segment.beats[1:]>start)))
    result.update(beat_bpm=rate['bpm'],overlapping_intervals=count)
    if count<6:return dict(result,warning='Fewer than six overlapping beat intervals')
    grid=start+np.arange(int(np.floor((end-start)*60))+1)/60
    spectrum=score_waveform(grid,np.interp(grid,segment.time,segment.waveform))
    result['spectral_bpm']=spectrum.bpm
    if spectrum.bpm is None:return dict(result,warning='Contact spectrum unavailable')
    if abs(rate['bpm']-spectrum.bpm)>5:return dict(result,warning='Contact beat/spectral rates differ by more than 5 BPM')
    return dict(result,bpm=rate['bpm'])
