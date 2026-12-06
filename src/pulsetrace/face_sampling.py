"""Optional paired sampling profiles; does not change the live face mask."""
import cv2
import numpy as np

METHODS=('fractional','stabilized_fractional')
CONFIG=dict(version=1,subdivisions=4,min_cutoff_hz=1.,beta=20.,derivative_cutoff_hz=1.,
    coordinate_units='Frame-normalized x/y',max_gap_seconds=.25,
    exclusions='Current tracked eye/mouth polygons in both alternatives',
    source='https://gery.casiez.net/1euro/',use='Recording only; baseline tracker and pulse decisions unchanged')
HOLES=((33,160,158,133,153,144),(362,385,387,263,373,380),
       (61,40,37,0,267,270,291,321,314,17,84,91))


def protocol(configuration):
    from .skin_screening import CONFIG as SCREEN_CONFIG,METHODS as SCREEN_METHODS
    if configuration==CONFIG:return CONFIG,METHODS
    if configuration==SCREEN_CONFIG:return SCREEN_CONFIG,SCREEN_METHODS
    raise ValueError('Unknown paired sampling configuration')


def missing(reason):
    return dict(status='unavailable',reason=reason,rgb=[None,None,None],pixels=0.)


def fractional_skin(bgr,points,*,exclusion_points=None):
    h,w=bgr.shape[:2];p=np.asarray(points,float)
    if (p.shape!=(478,2) or not np.isfinite(p).all() or (p<0).any()
            or (p[:,0]>=w).any() or (p[:,1]>=h).any()):return missing('invalid_face_geometry')
    # Work only inside the face rectangle. Four samples per pixel dimension
    # approximate fractional coverage; RGB itself is never resized or filtered.
    x0,y0=np.maximum(0,np.floor(p.min(0)-2)).astype(int)
    x1,y1=np.minimum([w,h],np.ceil(p.max(0)+3)).astype(int)
    scale=CONFIG['subdivisions'];height,width=y1-y0,x1-x0
    q=(p-[x0,y0]+.5)*scale-.5
    exclusions=q if exclusion_points is None else (np.asarray(exclusion_points,float)-[x0,y0]+.5)*scale-.5
    def polygon(indices=None):
        mask=np.zeros((height*scale,width*scale),np.uint8)
        vertices=q if indices is None else exclusions[list(indices)]
        hull=cv2.convexHull(np.rint(vertices*256).astype(np.int32))
        cv2.fillConvexPoly(mask,hull,1,shift=8)
        return mask
    outer=cv2.erode(polygon(),np.ones((2*scale+1,2*scale+1),np.uint8))
    for indices in HOLES:
        hole=cv2.dilate(polygon(indices),np.ones((4*scale+1,4*scale+1),np.uint8))
        outer[hole>0]=0
    weights=outer.reshape(height,scale,width,scale).mean(axis=(1,3))
    area=float(weights.sum())
    if area<30:return missing('invalid_face_geometry')
    rgb=np.einsum('ij,ijc->c',weights,bgr[y0:y1,x0:x1])[::-1]/area
    if not np.isfinite(rgb).all() or (rgb<=0).any():return missing('invalid_rgb')
    return dict(status='available',reason=None,rgb=rgb.tolist(),pixels=area)


class FaceSamplingComparison:
    def __init__(self,profile='geometry'):
        if profile is True:profile='geometry'  # Existing Python and CLI callers.
        if profile not in ('geometry','skin-glare'):raise ValueError('Unknown face sampling profile')
        self.screening=None;self.configuration=CONFIG;self.methods=METHODS
        if profile=='skin-glare':
            from .skin_screening import SkinGlareComparison,CONFIG as SCREEN_CONFIG,METHODS as SCREEN_METHODS
            self.screening=SkinGlareComparison();self.configuration=SCREEN_CONFIG;self.methods=SCREEN_METHODS
        self.reset()

    def reset(self):
        self.previous=None;self.filtered=None;self.velocity=None;self.time=None;self.shape=None
        if self.screening is not None:self.screening.reset()

    def sample(self,bgr,points,time):
        if self.screening is not None:return self.screening.sample(bgr,points,time)
        if not np.isfinite(time):raise ValueError('Comparison timestamp must be finite')
        if self.time is not None and time<=self.time:raise ValueError('Comparison timestamps must increase')
        if points is None:
            self.reset()
            return dict(type='face_sampling_comparison',time_s=float(time),methods={n:missing('face_not_tracked') for n in METHODS})
        p=np.asarray(points,float);h,w=bgr.shape[:2]
        if (p.shape!=(478,2) or not np.isfinite(p).all() or (p<0).any()
                or (p[:,0]>=w).any() or (p[:,1]>=h).any()):
            self.reset()
            return dict(type='face_sampling_comparison',time_s=float(time),methods={n:missing('invalid_face_geometry') for n in METHODS})
        normalized=p/[w,h]
        if self.time is None or time-self.time>.25 or self.shape!=bgr.shape:
            self.previous=normalized.copy();self.filtered=normalized.copy();self.velocity=np.zeros_like(normalized)
        else:
            dt=time-self.time
            def alpha(cutoff):return 1/(1+1/(2*np.pi*cutoff*dt))
            velocity=(normalized-self.previous)/dt
            a=alpha(CONFIG['derivative_cutoff_hz'])
            self.velocity=a*velocity+(1-a)*self.velocity
            a=alpha(CONFIG['min_cutoff_hz']+CONFIG['beta']*np.abs(self.velocity))
            self.filtered=a*normalized+(1-a)*self.filtered
        self.previous=normalized.copy();self.time=float(time);self.shape=bgr.shape
        return dict(type='face_sampling_comparison',time_s=float(time),methods=dict(
            fractional=fractional_skin(bgr,p),stabilized_fractional=fractional_skin(bgr,self.filtered*[w,h],exclusion_points=p)))
