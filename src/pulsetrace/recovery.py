"""Optional recovery backend and fixed-input filtering experiments, not live defaults."""
import hashlib
import importlib.util
from pathlib import Path

import cv2
import numpy as np
from scipy import signal,sparse
from scipy.sparse.linalg import spsolve

from .signal import analyze,prepare_series


PROFILES=('baseline','order1','prior100','prior100_order1')


def smoothness_prior(values,strength=100.):
    values=np.asarray(values,float)
    if values.ndim!=1 or len(values)<3 or not np.isfinite(values).all() or not np.isfinite(strength) or strength<=0:
        raise ValueError('Need a finite waveform and positive smoothness strength')
    n=len(values)
    d=sparse.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format='csc')
    return values-spsolve(sparse.eye(n,format='csc')+strength**2*(d.T@d),values)


def postprocessor(profile):
    if profile not in PROFILES:raise ValueError('Unknown filtering profile')
    if profile=='baseline':return None
    def apply(raw,fs):
        if profile.startswith('prior100'):raw=smoothness_prior(raw)
        order=1 if profile.endswith('order1') else 4
        return signal.sosfiltfilt(signal.butter(order,[40/60,200/60],fs=fs,btype='bandpass',output='sos'),raw)
    return apply


def analyze_filtered(time,rgb,profile='baseline',*,method='pos'):
    """Filter-only ablation on the original RGB input and analysis support."""
    return analyze(time,rgb,method=method,_postprocess=postprocessor(profile))


def score_waveform(time,values,profile='baseline',*,derivative=False,min_peak_fraction=.35):
    """All variants retain identical support, 40–200 band and spectral decisions."""
    callback=postprocessor(profile)
    t,x=np.asarray(time,float),np.asarray(values,float)
    if x.shape!=t.shape or not np.isfinite(x).all():raise ValueError('Need finite matching waveform and timestamps')
    if derivative:x=np.cumsum(x)
    dummy=np.ones((len(t),3))
    grid,_,_,_,_=prepare_series(t,dummy)
    source=np.interp(grid,t,x)
    return analyze(t,dummy,_source=lambda rgb,fs:source,_postprocess=callback,min_peak_fraction=min_peak_fraction)


def standardize(frames):
    # The pinned loader allocates float64 resized frames before standardization,
    # then converts to float32 when loading chunks into the model.
    x=np.asarray(frames,np.float64)
    if not np.isfinite(x).all():raise ValueError('Nonfinite model input')
    centered=x-x.mean()
    std=centered.std()
    return np.zeros_like(x,dtype=np.float32) if std==0 else (centered/std).astype(np.float32)


def first_face_box(rgb,cascade):
    boxes=cascade.detectMultiScale(rgb.astype(np.uint8))
    if len(boxes)!=1:raise ValueError('Recovery benchmark requires exactly one initial Haar face')
    box=boxes[0].copy()
    box[0]=max(0,box[0]-.25*box[2]);box[1]=max(0,box[1]-.25*box[3])
    box[2]=1.5*box[2];box[3]=1.5*box[3]
    return box.astype(int)


def crop_face(rgb,box):
    x,y,w,h=box
    crop=rgb[max(y,0):min(y+h,rgb.shape[0]),max(x,0):min(x+w,rgb.shape[1])]
    if not crop.size:raise ValueError('Empty face crop')
    return cv2.resize(crop,(72,72),interpolation=cv2.INTER_AREA)


def skin_mean(bgr,points):
    if points is None:return np.full(3,np.nan),0
    p=np.asarray(points)
    h,w=bgr.shape[:2]
    if (not np.isfinite(p).all() or (p[:,0]<0).any() or (p[:,0]>=w).any() or
        (p[:,1]<0).any() or (p[:,1]>=h).any()):return np.full(3,np.nan),0
    mask=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(mask,cv2.convexHull(np.rint(p).astype(np.int32)),255)
    mask=cv2.erode(mask,np.ones((3,3),np.uint8))
    for indices in [(33,160,158,133,153,144),(362,385,387,263,373,380),(61,40,37,0,267,270,291,321,314,17,84,91)]:
        hole=np.zeros_like(mask);cv2.fillConvexPoly(hole,cv2.convexHull(np.rint(p[list(indices)]).astype(np.int32)),255)
        mask[cv2.dilate(hole,np.ones((5,5),np.uint8))>0]=0
    count=int((mask>0).sum())
    return (bgr[mask>0].mean(axis=0)[::-1],count) if count>=30 else (np.full(3,np.nan),0)


def uniform_indices(time):
    t=np.asarray(time,float)
    if t.ndim!=1 or len(t)<2 or not np.isfinite(t).all() or (np.diff(t)<=0).any() or (np.diff(t)>.25).any():
        raise ValueError('Model input needs contiguous increasing timestamps')
    n=(int(np.floor((t[-1]-t[0])*30))+1)//10*10
    if n<2 or (n-1)/30<10:raise ValueError('Insufficient common model support')
    grid=t[0]+np.arange(n)/30
    right=np.minimum(np.searchsorted(t,grid),len(t)-1);left=np.maximum(right-1,0)
    nearest=np.where(abs(t[left]-grid)<=abs(t[right]-grid),left,right)
    return grid,nearest


class EfficientPhysBackend:
    def __init__(self,assets,registry,device='cpu'):
        root=Path(assets)
        for name in ('EfficientPhys.py','PURE_EfficientPhys.pth','LICENSE'):
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=registry['assets'][name]['sha256']:
                raise ValueError('Model asset checksum mismatch: '+name)
        try:import torch
        except ImportError as exc:raise ValueError('Optional PyTorch runtime is required; use the isolated neural environment') from exc
        spec=importlib.util.spec_from_file_location('pulsetrace_external_efficientphys',root/'EfficientPhys.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.torch,self.device=torch,device
        self.model=module.EfficientPhys(frame_depth=10,img_size=72)
        weights=torch.load(root/'PURE_EfficientPhys.pth',map_location='cpu',weights_only=True)
        self.model.load_state_dict({k.removeprefix('module.'):v for k,v in weights.items()},strict=True)
        self.model.to(device).eval()

    def predict_standardized(self,frames):
        x=np.asarray(frames,np.float32)
        if x.ndim!=4 or x.shape[1:]!=(72,72,3) or not len(x) or len(x)%10 or not np.isfinite(x).all():
            raise ValueError('EfficientPhys expects finite RGB frames, 72x72, with count divisible by 10')
        tensor=self.torch.from_numpy(x.transpose(0,3,1,2).copy()).to(self.device)
        tensor=self.torch.cat((tensor,tensor[-1:]),dim=0)
        with self.torch.inference_mode():result=self.model(tensor).cpu().numpy().ravel()
        if len(result)!=len(x) or not np.isfinite(result).all():raise ValueError('Invalid model waveform')
        return result

    def predict_window(self,frames):return self.predict_standardized(standardize(frames))

    def predict_native(self,frames):
        x=standardize(frames);count=len(x)//180*180
        if not count:raise ValueError('Video too short for native model chunks')
        return np.concatenate([self.predict_standardized(x[start:min(start+720,count)]) for start in range(0,count,720)])
