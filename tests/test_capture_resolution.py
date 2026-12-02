import threading

import cv2
import numpy as np
import pytest

from pulsetrace.capture import CameraSession,processing_frame,validate_capture_size
from pulsetrace.sampling import FrameSampler


def test_processing_limit_preserves_aspect_and_never_upscales():
    frame=np.zeros((1080,1920,3),np.uint8)
    assert processing_frame(frame,(640,480)).shape==(360,640,3)
    assert processing_frame(frame,None) is frame
    small=np.zeros((240,320,3),np.uint8)
    assert processing_frame(small,(640,480)) is small


@pytest.mark.parametrize('size',[(0,480),(-1,480),(640,),True,(640.,480),(True,480)])
def test_invalid_dimensions_rejected(size):
    with pytest.raises(ValueError,match='Capture size'):validate_capture_size(size)


def test_ignored_driver_request_still_limits_processing_and_preserves_clock_and_reset():
    events=[threading.Event(),threading.Event()];observed=[];samples=[]
    class Capture:
        index=0
        settings=[]
        released=False
        def isOpened(self):return True
        def set(self,prop,value):self.settings.append((prop,value));return False
        def get(self,prop):return 30.
        def getBackendName(self):return 'fixture'
        def read(self):
            i=self.index
            if i:assert events[i-1].wait(timeout=5)
            self.index+=1
            return (True,np.zeros(((64,128,3) if i==0 else (96,192,3)),np.uint8)) if i<2 else (False,None)
        def release(self):self.released=True
    class Tracker:
        def detect(self,frame,time):observed.append((frame.shape,time));return None
    class Sampler:
        core=FrameSampler()
        def sample(self,frame,points,time):
            sample=self.core.sample(frame,points,time);samples.append(sample)
            events[len(samples)-1].set();return sample
    capture=Capture();clock=iter([100.,101.,102.,103.])
    with CameraSession(Tracker(),Sampler(),capture_size=(64,48),capture_factory=lambda _:capture,clock=lambda:next(clock)) as camera:
        assert camera.done.wait(timeout=5)
    assert observed==[((32,64,3),1.),((32,64,3),2.)]
    assert samples[1].reset_reason=='camera_format_change'
    assert capture.released
    stats=camera.statistics()
    assert stats['requested_capture_size']==[64,48]
    assert stats['latest_frame_shape']==[96,192,3]
    assert stats['latest_processing_frame_shape']==[32,64,3]
    assert stats['resolution_request_accepted']==dict(width=False,height=False)
    assert stats['software_resized_frames']==2
    assert (cv2.CAP_PROP_FRAME_WIDTH,64) in capture.settings
    assert (cv2.CAP_PROP_FRAME_HEIGHT,48) in capture.settings
    assert not any(prop==cv2.CAP_PROP_FPS for prop,value in capture.settings)


def test_invalid_cli_resolution_fails_before_tracker_or_camera(monkeypatch):
    from pulsetrace.cli import main
    import pulsetrace.tracking
    def forbidden(*args,**kwargs):pytest.fail('Invalid configuration must not open camera/tracker')
    monkeypatch.setattr(pulsetrace.tracking,'FaceTracker',forbidden)
    with pytest.raises(SystemExit):main(['webcam','--model','missing.task','--capture-size','0','480'])


@pytest.mark.parametrize('flags,expected',[([],(640,480)),(['--native-resolution'],None),(['--capture-size','1280','720'],(1280,720))])
def test_webcam_cli_forwards_default_native_and_custom_dimensions(flags,expected,monkeypatch,tmp_path,capsys):
    from pulsetrace.cli import main
    import pulsetrace.tracking
    import pulsetrace.live
    class Tracker:
        def __init__(self,*args):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
    seen=[]
    def webcam(tracker,output,**kwargs):seen.append(kwargs['capture_size']);return dict(estimated_windows=1)
    monkeypatch.setattr(pulsetrace.tracking,'FaceTracker',Tracker)
    monkeypatch.setattr(pulsetrace.live,'webcam',webcam)
    assert main(['webcam','--model','fixture.task','--output',str(tmp_path),*flags])==0
    assert seen==[expected]
    capsys.readouterr()
