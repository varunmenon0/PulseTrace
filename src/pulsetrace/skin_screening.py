"""Optional fixed pixel screen; never supplies the live heart-rate source."""
import cv2
import numpy as np

METHODS=('skin_glare',)
CONFIG=dict(version=2,profile='skin-glare',minimum_retained_pixels=30,
    max_channel_inclusive=250,min_luma_inclusive=35,cb_inclusive=[77,127],cr_inclusive=[133,173],
    color_conversion='Full-range BT.601: Y=.299R+.587G+.114B; Cb=128-.168736R-.331264G+.5B; Cr=128+.5R-.418688G-.081312B',
    geometry='Original integer-rounded hull, 3x3 erosion, original eye/mouth holes with 5x5 dilation',
    max_gap_seconds=.25,membership='Current frame only; no RGB resizing, temporal smoothing or cached color selection',
    flip_metric='Classification changes on consecutive overlapping original masks in image coordinates; not skin-point correspondence',
    source='https://bodly.app/_next/static/chunks/4028-72ec145f3488da73.js',
    use='Recording only; baseline tracker and pulse decisions unchanged')
HOLES=((33,160,158,133,153,144),(362,385,387,263,373,380),
       (61,40,37,0,267,270,291,321,314,17,84,91))


def original_mask(bgr,points):
    """Mirror the frozen skin_mean raster geometry without changing that source."""
    if points is None:return None
    p=np.asarray(points,float);h,w=bgr.shape[:2]
    if (p.shape!=(478,2) or not np.isfinite(p).all() or (p<0).any()
            or (p[:,0]>=w).any() or (p[:,1]>=h).any()):return None
    mask=np.zeros((h,w),np.uint8)
    cv2.fillConvexPoly(mask,cv2.convexHull(np.rint(p).astype(np.int32)),255)
    mask=cv2.erode(mask,np.ones((3,3),np.uint8))
    for indices in HOLES:
        hole=np.zeros_like(mask)
        cv2.fillConvexPoly(hole,cv2.convexHull(np.rint(p[list(indices)]).astype(np.int32)),255)
        mask[cv2.dilate(hole,np.ones((5,5),np.uint8))>0]=0
    return mask>0


def pixel_selection(rgb):
    """Return disjoint clipped, dark and chroma removals, then retained pixels."""
    r,g,b=np.asarray(rgb,float).T
    clipped=np.maximum.reduce((r,g,b))>CONFIG['max_channel_inclusive']
    dark=~clipped & (.299*r+.587*g+.114*b<CONFIG['min_luma_inclusive'])
    cb=128-.168736*r-.331264*g+.5*b;cr=128+.5*r-.418688*g-.081312*b
    cb_low,cb_high=CONFIG['cb_inclusive'];cr_low,cr_high=CONFIG['cr_inclusive']
    chroma=~(clipped|dark) & ((cb<cb_low)|(cb>cb_high)|(cr<cr_low)|(cr>cr_high))
    return clipped,dark,chroma,~(clipped|dark|chroma)


class SkinGlareComparison:
    def __init__(self):self.reset()

    def reset(self):
        self.time=None;self.shape=None;self.original=None;self.retained=None

    def sample(self,bgr,points,time):
        if not np.isfinite(time) or (self.time is not None and time<=self.time):
            raise ValueError('Comparison timestamps must be finite and increase')
        if self.time is None or time-self.time>CONFIG['max_gap_seconds'] or self.shape!=bgr.shape:
            self.original=self.retained=None
        self.time=float(time);self.shape=bgr.shape
        def result(reason,rgb=None,pixels=0,screening=None):
            item=dict(status='available' if reason is None else 'unavailable',reason=reason,
                rgb=rgb if rgb is not None else [None,None,None],pixels=pixels,screening=screening)
            return dict(type='face_sampling_comparison',time_s=float(time),methods=dict(skin_glare=item))
        mask=original_mask(bgr,points)
        if mask is None or np.count_nonzero(mask)<30:
            self.original=self.retained=None
            return result('face_not_tracked' if points is None else 'invalid_face_geometry')
        rgb=np.asarray(bgr[mask][:,::-1],float)
        if not np.isfinite(rgb).all() or (rgb<0).any() or (rgb>255).any():
            self.original=self.retained=None
            return result('invalid_rgb')
        clipped,dark,chroma,keep=pixel_selection(rgb)
        retained=np.zeros_like(mask);retained[mask]=keep
        common=0;flip=None
        if self.original is not None:
            overlap=mask & self.original;common=int(overlap.sum())
            if common:flip=float(np.count_nonzero((retained ^ self.retained)&overlap)/common)
        count=int(keep.sum());candidates=len(rgb)
        diagnostics=dict(candidate_pixels=candidates,retained_pixels=count,
            removed_clipped_pixels=int(clipped.sum()),removed_dark_pixels=int(dark.sum()),
            removed_chroma_pixels=int(chroma.sum()),retained_fraction=count/candidates,
            classification_flip_fraction=flip,flip_common_pixels=common)
        self.original=mask;self.retained=retained
        if count<CONFIG['minimum_retained_pixels']:
            return result('insufficient_screened_pixels',screening=diagnostics)
        return result(None,rgb=rgb[keep].mean(axis=0).tolist(),pixels=count,screening=diagnostics)
