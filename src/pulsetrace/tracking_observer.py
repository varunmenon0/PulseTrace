"""Optional image-motion observations, independent of pulse/quality decisions.

Sparse Lucas–Kanade flow and a robust per-region similarity transform compare
image texture movement with landmark-center movement. This is not ground truth:
lighting, deformation, blur and texture loss can defeat optical flow too.
"""
import cv2
import numpy as np

from .regions import REGIONS


class TrackingObserver:
    def __init__(self):
        self.previous=None

    @staticmethod
    def configuration():
        return dict(version=1,max_image_dimension=640,max_features_per_region=40,
            feature_quality=.01,feature_spacing_px=5,lk_window_px=15,lk_pyramid_levels=2,
            forward_backward_limit_px=1.,ransac_threshold_px=2.,minimum_tracks=6,
            minimum_inlier_fraction=.5,max_gap_seconds=.25,
            use='observational only; does not modify landmarks, masks or pulse decisions')

    def observe(self,bgr,landmarks,time):
        previous=self.previous
        result=dict(type='tracking_observation',time_s=float(time) if np.isfinite(time) else None,
                    previous_time_s=None if previous is None else previous[0],
                    status='unavailable',reason=None,regions={})
        if not np.isfinite(time) or (previous is not None and time<=previous[0]):
            self.previous=None;result['reason']='invalid_time';return result
        if landmarks is None:
            self.previous=None;result['reason']='face_not_tracked';return result
        points=np.asarray(landmarks,float)
        required=max(263,max(i for indices in REGIONS.values() for i in indices))
        if points.ndim!=2 or points.shape[1]!=2 or len(points)<=required or not np.isfinite(points).all():
            self.previous=None;result['reason']='invalid_landmarks';return result
        h,w=bgr.shape[:2];resize_scale=min(1.,640/max(h,w))
        width,height=max(1,round(w*resize_scale)),max(1,round(h*resize_scale))
        gray=cv2.cvtColor(cv2.resize(bgr,(width,height),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        points=points*np.array([width/w,height/h])
        scale=float(np.linalg.norm(points[33]-points[263]))
        if scale<=1:
            self.previous=None;result['reason']='invalid_face_scale';return result
        self.previous=(float(time),bgr.shape,gray,points.copy())
        if previous is None:
            result['reason']='first_frame';return result
        if previous[1]!=bgr.shape or time-previous[0]>.25:
            result['reason']='format_change' if previous[1]!=bgr.shape else 'timestamp_gap'
            return result
        for name,indices in REGIONS.items():
            try:result['regions'][name]=self._region(previous[2],gray,previous[3][list(indices)],points[list(indices)],scale)
            except cv2.error:
                result['regions'][name]=dict(status='unavailable',reason='optical_flow_error')
        if any(r['status']=='observed' for r in result['regions'].values()):
            result['status']='observed'
        else:result['reason']='no_usable_region_flow'
        return result

    @staticmethod
    def _region(before,after,old_points,new_points,scale):
        result=dict(status='unavailable',reason=None,
                    landmark_displacement_face_units=float(np.linalg.norm(new_points.mean(axis=0)-old_points.mean(axis=0))/scale))
        mask=np.zeros(before.shape,np.uint8)
        cv2.fillConvexPoly(mask,np.rint(old_points).astype(np.int32),255)
        corners=cv2.goodFeaturesToTrack(before,maxCorners=40,qualityLevel=.01,minDistance=5,mask=mask)
        result['detected_features']=0 if corners is None else len(corners)
        if corners is None or len(corners)<6:
            result['reason']='too_few_features';return result
        options=dict(winSize=(15,15),maxLevel=2,
                     criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
        forward,status,_=cv2.calcOpticalFlowPyrLK(before,after,corners,None,**options)
        if forward is None or status is None:
            result['reason']='no_forward_flow';return result
        backward,back_status,_=cv2.calcOpticalFlowPyrLK(after,before,forward,None,**options)
        if backward is None or back_status is None:
            result['reason']='no_backward_flow';return result
        a,b,c=corners.reshape(-1,2),forward.reshape(-1,2),backward.reshape(-1,2)
        error=np.linalg.norm(c-a,axis=1)
        inside=(b[:,0]>=0)&(b[:,0]<after.shape[1])&(b[:,1]>=0)&(b[:,1]<after.shape[0])
        valid=(status.ravel()==1)&(back_status.ravel()==1)&np.isfinite(b).all(axis=1)&inside&np.isfinite(error)&(error<=1.)
        result['tracked_features']=int(valid.sum())
        if valid.sum()<6:
            result['reason']='too_few_consistent_tracks';return result
        transform,inliers=cv2.estimateAffinePartial2D(a[valid],b[valid],method=cv2.RANSAC,ransacReprojThreshold=2.)
        if transform is None or inliers is None or not np.isfinite(transform).all():
            result['reason']='no_transform';return result
        count=int(inliers.sum());fraction=count/int(valid.sum())
        if count<6 or fraction<.5:
            result['reason']='insufficient_transform_support';return result
        predicted=old_points@transform[:,:2].T+transform[:,2]
        result.update(status='observed',reason=None,inlier_features=count,inlier_fraction=fraction,
            median_forward_backward_error_px=float(np.median(error[valid])),
            image_displacement_face_units=float(np.linalg.norm(predicted.mean(axis=0)-old_points.mean(axis=0))/scale),
            landmark_image_residual_face_units=float(np.linalg.norm(new_points.mean(axis=0)-predicted.mean(axis=0))/scale))
        return result
