import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest


@pytest.fixture
def modules():
    folder=Path(__file__).parents[1]/'scripts';sys.path.insert(0,str(folder))
    try:
        import record_validation_session as capture
        import analyze_validation_session as analysis
    finally:sys.path.remove(str(folder))
    return capture,analysis


def short_recording(capture,folder):
    rec=capture.Recorder(folder,container_fps=15)
    rec.start(5.)
    times=[5.,5.021,5.079,5.12,5.153,5.202,5.25,5.301]
    rng=np.random.default_rng(3)
    for t in times:rec.sample(rng.integers(0,256,(24,32,3),dtype=np.uint8),None,t)
    rec.mark(5.15);rec.mark(5.25)  # Preserve rapid/accidental marks; don't repair them.
    result=rec.finish(stopped_at=6.)
    assert result['status']=='interrupted' and result['frame_verification']['passed']
    return rec,times


def test_lossless_roundtrip_uses_irregular_source_times_instead_of_playback_fps(modules,tmp_path):
    capture,_=modules;rec,times=short_recording(capture,tmp_path/'capture')
    meta,frames,marks=capture.load_session(rec.folder)
    with capture.ClockedVideo(rec.folder/'vid.avi',frames) as reader:
        assert reader.capture.get(cv2.CAP_PROP_FPS)==15
        assert [frame.time for frame in reader]==times
    assert meta['frame_count']==8 and meta['manual_mark_count']==2
    np.testing.assert_array_equal(marks,[5.15,5.25])


@pytest.mark.parametrize('problem',['extra_log_row','missing_log_row','hash','time','index'])
def test_bad_frame_pairing_is_not_repaired(modules,tmp_path,problem):
    capture,_=modules;rec,_=short_recording(capture,tmp_path/'capture')
    frames=[dict(f) for f in rec.frames]
    if problem=='extra_log_row':frames.append(dict(frames[-1],frame_index=8,time_s=5.5))
    elif problem=='missing_log_row':frames.pop()
    elif problem=='hash':frames[3]['bgr_sha256']='0'*64
    elif problem=='time':frames[3]['time_s']=frames[2]['time_s']
    else:frames[3]['frame_index']=5
    with pytest.raises(ValueError):capture.verify_video(rec.folder/'vid.avi',frames)


def test_changed_reference_file_breaks_session_identity(modules,tmp_path):
    capture,_=modules;rec,_=short_recording(capture,tmp_path/'capture')
    with (rec.folder/'marks.jsonl').open('a') as file:file.write('{}\n')
    with pytest.raises(ValueError,match='hashes'):capture.load_session(rec.folder)


def test_mouse_double_click_sequences_count_one_mark_per_physical_down_edge(modules):
    capture,_=modules;marks=[];mouse=capture.MouseEdges(lambda:marks.append(1))
    for event in (cv2.EVENT_LBUTTONDOWN,cv2.EVENT_LBUTTONDBLCLK,cv2.EVENT_LBUTTONUP,
                  cv2.EVENT_LBUTTONDBLCLK,cv2.EVENT_LBUTTONDOWN,cv2.EVENT_LBUTTONUP):
        mouse(event,100,630,0,None)
    assert len(marks)==2
    mouse(cv2.EVENT_LBUTTONDOWN,0,0,0,None);mouse(cv2.EVENT_LBUTTONUP,0,0,0,None)
    assert len(marks)==2


def test_recording_view_is_constant_despite_time_and_mark_updates(modules,tmp_path):
    capture,_=modules;rec=capture.Recorder(tmp_path/'capture');rec.start(5.)
    frame=np.full((240,320,3),100,np.uint8)
    before=capture.preview(frame,rec,5.5,True)
    rec.mark(6.);rec.mark(6.7)
    after=capture.preview(frame,rec,7.,True)
    np.testing.assert_array_equal(before,after)
    rec.close()


def test_no_lossy_fallback_on_encoder_failure(modules,tmp_path):
    capture,_=modules;released=[]
    class FailedWriter:
        def isOpened(self):return False
        def release(self):released.append(True)
    rec=capture.Recorder(tmp_path/'capture',writer_factory=lambda *a:FailedWriter());rec.start(0)
    with pytest.raises(OSError,match='FFV1'):rec.sample(np.zeros((24,32,3),np.uint8),None,.1)
    result=rec.finish(stopped_at=.2,error='encoder failed')
    assert result['status']=='failed' and released
    with pytest.raises(ValueError,match='failed'):capture.load_session(rec.folder)


def test_manual_rates_are_blind_and_unsupported_marks_stay_unreferenced(modules):
    _,analysis=modules;marks=np.arange(0,25,2/3)
    ref=analysis.ManualReference(marks)
    assert ref(2,14)['bpm']==pytest.approx(90)
    assert ref(2,14)['sensor_quality'] is False
    assert analysis.ManualReference([])(2,14)['bpm'] is None
    assert ref(-1,11)['bpm'] is None
    gap=np.delete(marks,[10,11])
    assert analysis.ManualReference(gap)(2,14)['bpm'] is None
    extra=np.sort(np.r_[marks,marks[10]+.1])
    assert analysis.ManualReference(extra)(2,14)['bpm'] is None
    # A single missed beat can stay inside the permitted RR range. It remains
    # uncorrected and can bias the manual comparator; it isn't sensor truth.
    missed=analysis.ManualReference(np.delete(marks,10))(2,14)
    assert missed['bpm'] is not None and missed['bpm']<90


def test_manual_summary_does_not_label_differences_as_accuracy(modules):
    _,analysis=modules
    rows=[dict(nominal_reference=dict(bpm=90.),outcomes=dict(pos=dict(status='estimate',bpm=96.,error_bpm=6.)))]
    result=analysis.manual_differences(rows)
    assert result['lanes']['pos']['mean_absolute_difference_bpm']==6
    assert 'mae_bpm' not in result['lanes']['pos'] and 'max_error_bpm' not in result['lanes']['pos']
    assert 'not clinical' in result['scope']


def test_preview_failure_releases_the_camera_and_retains_failed_status(modules,tmp_path,monkeypatch):
    capture,_=modules;closed=[]
    class Camera:
        error=None
        def __init__(self,*a,**kw):pass
        def __enter__(self):return self
        def __exit__(self,*a):closed.append(True)
        def statistics(self):return {}
    monkeypatch.setattr(capture,'CameraSession',Camera)
    def fail(*args):raise RuntimeError('preview unavailable')
    monkeypatch.setattr(capture.cv2,'namedWindow',fail)
    monkeypatch.setattr(capture.cv2,'destroyAllWindows',lambda:None)
    result=capture.record(tmp_path/'capture')
    assert closed and result['status']=='failed' and result['error']=='preview unavailable'


def test_existing_folder_and_invalid_duration_fail_before_camera_access(modules,tmp_path,monkeypatch):
    capture,_=modules
    monkeypatch.setattr(capture,'CameraSession',lambda *a,**k:pytest.fail('Camera must not open'))
    with pytest.raises(FileExistsError):capture.record(tmp_path)
    with pytest.raises(ValueError):capture.record(tmp_path/'new',seconds=float('nan'))


def test_failed_first_crop_is_reported_without_replacing_it_or_blocking_other_lanes(modules,tmp_path,monkeypatch):
    _,analysis=modules
    import validate_independent_baseline as baseline
    from pulsetrace.signal import pulse_source
    from pulsetrace.video import Frame
    from test_face_sampling_comparison import fixture
    image,points=fixture();attempts=[]
    class Reader:
        timestamp_fallbacks=0
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def __iter__(self):
            for i,t in enumerate(np.arange(0,20,1/15)):
                frame=np.broadcast_to(np.array([80.,110.,150.])+np.sin(2*np.pi*1.4*t)*np.array([.2,2.,.4]),image.shape).astype(np.uint8)
                yield Frame(i,float(t),frame)
    class Tracker:
        def __init__(self,*args):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def detect(self,*args):return points
    def missing(*args):attempts.append(1);raise ValueError('Ambiguous first-frame crop')
    monkeypatch.setattr(baseline,'FaceTracker',Tracker)
    monkeypatch.setattr(baseline,'first_face_box',missing)
    monkeypatch.setattr(baseline.cv2,'CascadeClassifier',lambda *args:object())
    data,windows,crops,report=baseline.collect(tmp_path,tmp_path/'analysis',None,None,None,
        reader_factory=lambda path:Reader(),allow_crop_failure=True)
    assert len(attempts)==1 and report['crop_error']=='Ambiguous first-frame crop'
    assert np.isnan(crops).all() and report['crop_parity_frames']==0
    independent=type('Source',(),{'source':staticmethod(lambda rgb,fs:pulse_source(rgb,fs,'pos'))})()
    rows=baseline.compare(data,windows,independent,crop_rgb=crops,reference_provider=analysis.ManualReference([]))
    assert any(row['outcomes']['current_face_pos']['bpm'] is not None for row in rows)
    assert all(row['outcomes']['independent_fixed_crop_pos']['bpm'] is None for row in rows)
