import json

import cv2
import numpy as np
import pytest

from pulsetrace.controlled import ControlledTracker
from pulsetrace.regions import REGIONS
from pulsetrace.tracking_observer import TrackingObserver


def fixture():
    gray=np.random.default_rng(17).integers(30,225,(240,320),dtype=np.uint8)
    image=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    points=ControlledTracker().detect(image,0.)
    return image,points


def test_known_image_translation_matches_landmarks_without_residual():
    frame,points=fixture();observer=TrackingObserver()
    assert observer.observe(frame,points,0.)['reason']=='first_frame'
    shift=np.array([3.,-2.]);m=np.column_stack((np.eye(2),shift))
    moved=cv2.warpAffine(frame,m,(320,240))
    result=observer.observe(moved,points+shift,.04)
    assert result['status']=='observed'
    expected=np.linalg.norm(shift)/np.linalg.norm(points[33]-points[263])
    for region in result['regions'].values():
        assert region['status']=='observed'
        assert region['image_displacement_face_units']==pytest.approx(expected,abs=.004)
        assert region['landmark_displacement_face_units']==pytest.approx(expected)
        assert region['landmark_image_residual_face_units']<.004
    json.dumps(result,allow_nan=False)


def test_static_image_with_artificial_landmark_shift_reports_mismatch():
    frame,points=fixture();observer=TrackingObserver();observer.observe(frame,points,0.)
    result=observer.observe(frame,points+[8.,-5.],.04)
    for region in result['regions'].values():
        assert region['status']=='observed'
        assert region['image_displacement_face_units']<.001
        assert region['landmark_displacement_face_units']>.05
        assert region['landmark_image_residual_face_units']>.05


def test_scaled_rotated_image_is_distinct_from_translation_only_jitter():
    frame,points=fixture();observer=TrackingObserver();observer.observe(frame,points,0.)
    transform=cv2.getRotationMatrix2D((160,120),2.,1.02)
    moved=cv2.warpAffine(frame,transform,(320,240))
    changed=points@transform[:,:2].T+transform[:,2]
    result=observer.observe(moved,changed,.04)
    for region in result['regions'].values():
        assert region['status']=='observed'
        assert region['landmark_image_residual_face_units']<.008


def test_featureless_video_stays_unavailable_instead_of_claiming_no_motion():
    frame,points=fixture();frame[:]=100;observer=TrackingObserver()
    observer.observe(frame,points,0.)
    result=observer.observe(frame,points,.04)
    assert result['status']=='unavailable'
    assert all(r['reason']=='too_few_features' for r in result['regions'].values())
    assert all('image_displacement_face_units' not in r for r in result['regions'].values())


def test_optical_flow_errors_are_unavailable_observations_not_capture_failures(monkeypatch):
    frame,points=fixture();observer=TrackingObserver();observer.observe(frame,points,0.)
    def fail(*args,**kwargs):raise cv2.error('injected optical flow failure')
    monkeypatch.setattr(cv2,'calcOpticalFlowPyrLK',fail)
    result=observer.observe(frame,points,.04)
    assert result['status']=='unavailable'
    assert all(r['reason']=='optical_flow_error' for r in result['regions'].values())


@pytest.mark.parametrize('kind',['gap','shape','lost_face','invalid_points','scale','time'])
def test_invalid_pairs_reset_and_do_not_compare_across_discontinuities(kind):
    frame,points=fixture();observer=TrackingObserver();observer.observe(frame,points,0.)
    if kind=='gap':result=observer.observe(frame,points,.4)
    elif kind=='shape':result=observer.observe(frame[:200],points,.04)
    elif kind=='lost_face':result=observer.observe(frame,None,.04)
    elif kind=='invalid_points':result=observer.observe(frame,np.full_like(points,np.nan),.04)
    elif kind=='scale':
        points[263]=points[33];result=observer.observe(frame,points,.04)
    else:result=observer.observe(frame,points,float('nan'))
    assert result['status']=='unavailable' and result['regions']=={}
    json.dumps(result,allow_nan=False)


def test_optional_observer_never_changes_same_frame_rgb_geometry_or_pulse_windows():
    from pulsetrace.sampling import FrameSampler
    from pulsetrace.streaming import PulseStream
    from test_streaming import samples
    frame,points=fixture();original=frame.copy();original_points=points.copy()
    a=FrameSampler();b=FrameSampler(tracking_diagnostics=True)
    for i in range(3):
        plain=a.sample(frame,points,i/30);observed=b.sample(frame,points,i/30)
        assert observed.tracking_observation is not None
        for field in ('rgb','geometry','pixels','patch_rgb','patch_pixels'):
            for n in getattr(plain,field):
                np.testing.assert_array_equal(getattr(plain,field)[n],getattr(observed,field)[n])
    np.testing.assert_array_equal(frame,original);np.testing.assert_array_equal(points,original_points)
    plain,observed=PulseStream(),PulseStream();x=[];y=[]
    for s in samples(14):
        x.extend(r.to_dict() for r in plain.push(s))
        s.tracking_observation=dict(status='observed',regions={n:dict(image_displacement_face_units=0.) for n in REGIONS})
        y.extend(r.to_dict() for r in observed.push(s))
    assert x==y and len(x)==1


def test_opt_in_webcam_log_pairs_with_archive_and_summary_rejects_modified_files(tmp_path,monkeypatch,capsys):
    import hashlib
    import importlib.util
    import queue
    import threading
    from pathlib import Path
    import pulsetrace.capture
    import pulsetrace.live as live
    import pulsetrace.tracking
    from pulsetrace.cli import main
    from pulsetrace.streaming import PulseStream
    from test_streaming import samples
    frame,points=fixture()
    expected=[]
    class Tracker:
        def __init__(self,*args):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
    class Camera:
        def __init__(self,tracker,sampler,**kwargs):
            assert sampler.tracking_observer is not None
            engine=PulseStream(agreement_policy='flag',window_policy='continuous')
            data=list(samples(14));self.queue=queue.Queue()
            for s in data:
                s.tracking_observation=sampler.tracking_observer.observe(frame,points,s.time)
                expected.extend(r.to_dict() for r in engine.push(s))
                self.queue.put(s)
            self.frames=len(data);self.dropped_samples=0;self.error=None
            self.done=threading.Event();self.done.set()
            self.started=live.time.monotonic()-data[-1].time
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def statistics(self):return dict(backend='mock')
    monkeypatch.setattr(pulsetrace.capture,'CameraSession',Camera)
    monkeypatch.setattr(pulsetrace.tracking,'FaceTracker',Tracker)
    output=tmp_path/'capture'
    assert main(['webcam','--model','fixture.task','--no-preview','--primary-source','patches',
                 '--prepare-seconds','0','--camera-controls','off','--update-seconds','6','--tracking-diagnostics','--output',str(output)])==0
    summary=json.loads((output/'stream-summary.json').read_text())
    config=summary['tracking_diagnostics']
    assert config['samples_sha256']==hashlib.sha256((output/'samples.jsonl').read_bytes()).hexdigest()
    assert config['sample_status_counts']=={'first_frame':1,'observed':419}
    rows=[json.loads(l) for l in (output/'stream.jsonl').read_text().splitlines()]
    actual=[{k:v for k,v in r.items() if k not in ('emitted_at_s','computation_seconds','capture_timing')}
            for r in rows if r['type']=='window']
    assert actual==json.loads(json.dumps(expected)) and len(actual)==1
    path=Path(__file__).parents[1]/'scripts/summarize_tracking.py'
    spec=importlib.util.spec_from_file_location('tracking_summary',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    report=module.run(output/'tracking.jsonl',tmp_path/'report')
    assert report['paired_samples_verified'] and report['consumed_samples']==420
    assert all(r['observed_pairs']==419 for r in report['regions'].values())
    with pytest.raises(ValueError,match='separate output'):module.run(output/'tracking.jsonl',output)
    with (output/'tracking.jsonl').open('a') as log:log.write('{}\n')
    with pytest.raises(ValueError,match='checksums'):module.run(output/'tracking.jsonl',tmp_path/'bad')
    capsys.readouterr()
