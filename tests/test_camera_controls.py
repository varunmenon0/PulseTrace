from types import SimpleNamespace

import pytest

from pulsetrace.camera_controls import AVFoundationControls, UnavailableControls, make_camera_controls


FRAMEWORK=SimpleNamespace(AVCaptureExposureModeLocked=0,AVCaptureWhiteBalanceModeLocked=0,AVCaptureFocusModeLocked=0)


class Device:
    def __init__(self, unsupported=(), ignored=(), denied=False):
        self.modes=dict(exposure=2,white_balance=2,focus=2)
        self.unsupported=unsupported;self.ignored=ignored;self.denied=denied
        self.busy=False;self.writes=[];self.configuration_locked=False
    def localizedName(self):return 'Fixture camera'
    def uniqueID(self):return 'fixture'
    def exposureMode(self):return self.modes['exposure']
    def whiteBalanceMode(self):return self.modes['white_balance']
    def focusMode(self):return self.modes['focus']
    def isExposureModeSupported_(self,mode):return 'exposure' not in self.unsupported
    def isWhiteBalanceModeSupported_(self,mode):return 'white_balance' not in self.unsupported
    def isFocusModeSupported_(self,mode):return 'focus' not in self.unsupported
    def isAdjustingExposure(self):return self.busy
    def isAdjustingWhiteBalance(self):return self.busy
    def isAdjustingFocus(self):return self.busy
    def lockForConfiguration_(self,error):self.configuration_locked=not self.denied;return not self.denied,None
    def unlockForConfiguration(self):self.configuration_locked=False
    def set(self,name,mode):
        assert self.configuration_locked
        self.writes.append((name,mode))
        if name not in self.ignored:self.modes[name]=mode
    def setExposureMode_(self,mode):self.set('exposure',mode)
    def setWhiteBalanceMode_(self,mode):self.set('white_balance',mode)
    def setFocusMode_(self,mode):self.set('focus',mode)


def test_lock_requires_readback_and_settling_and_restores_original_modes():
    device=Device();controls=AVFoundationControls(device,FRAMEWORK)
    report=controls.request_lock(3)
    assert report['status']=='verifying'
    assert not device.configuration_locked
    assert controls.observe(3.4)['status']=='verifying'
    assert controls.observe(3.6)['status']=='locked'
    report['controls']['exposure']['status']='tampered'
    assert controls.observe(3.7)['controls']['exposure']['status']=='locked'
    controls.restore()
    assert set(device.modes.values())=={2} and not device.configuration_locked


def test_acknowledged_but_ignored_setter_never_claims_all_controls_locked():
    device=Device(ignored=('exposure',));controls=AVFoundationControls(device,FRAMEWORK)
    controls.request_lock(0)
    report=controls.observe(2.1)
    assert report['status']=='unverified'
    assert report['controls']['exposure']['observed_mode']==2
    assert report['controls']['exposure']['status']!='locked'
    controls.restore()
    assert device.exposureMode()==2


def test_fixed_focus_or_unsupported_control_does_not_block_other_locks():
    device=Device(unsupported=('focus',));controls=AVFoundationControls(device,FRAMEWORK)
    controls.request_lock(0)
    report=controls.observe(.6)
    assert report['status']=='partially_locked'
    assert report['controls']['focus']['status']=='unsupported'
    assert not any(name=='focus' for name,_ in device.writes)


def test_configuration_denied_is_reported_and_no_modes_change():
    device=Device(denied=True);controls=AVFoundationControls(device,FRAMEWORK)
    report=controls.request_lock(0)
    assert report['status']=='failed'
    assert not device.writes
    controls.restore()


def test_readback_detects_a_lost_lock():
    device=Device();controls=AVFoundationControls(device,FRAMEWORK)
    controls.request_lock(0);assert controls.observe(.6)['status']=='locked'
    device.modes['exposure']=2
    assert controls.observe(.7)['status']=='changed'


def test_restore_checks_readback_and_attempts_other_modes_after_a_failure():
    device=Device();controls=AVFoundationControls(device,FRAMEWORK)
    controls.request_lock(0);device.ignored=('exposure',)
    with pytest.raises(RuntimeError,match='Original mode was not restored'):controls.restore()
    assert device.modes==dict(exposure=0,white_balance=2,focus=2)
    assert not device.configuration_locked


def test_no_supported_modes_and_explicit_off_fall_back_without_false_success():
    device=Device(unsupported=('focus','exposure','white_balance'))
    controls=AVFoundationControls(device,FRAMEWORK)
    assert controls.request_lock(0)['status']=='unsupported'
    assert not device.writes
    assert UnavailableControls('no adapter').observe(0)['status']=='unsupported'
    assert make_camera_controls('fixture',0,policy='off').observe(0)['status']=='off'
    assert make_camera_controls('fixture',0).observe(0)['status']=='unsupported'


def test_native_device_order_matches_reviewed_opencv_backend(monkeypatch):
    import sys,cv2
    import pulsetrace.camera_controls as module
    a,b=Device(),Device()
    a.uniqueID=lambda:'B';b.uniqueID=lambda:'A'
    native=SimpleNamespace(**vars(FRAMEWORK),AVMediaTypeVideo='video',AVMediaTypeMuxed='muxed',
        AVCaptureDevice=SimpleNamespace(devicesWithMediaType_=lambda kind:[a,b] if kind=='video' else []))
    monkeypatch.setitem(sys.modules,'AVFoundation',native)
    monkeypatch.setattr(module.sys,'platform','darwin');monkeypatch.setattr(cv2,'__version__','4.14.0')
    assert make_camera_controls('AVFOUNDATION',0).device is b
    assert make_camera_controls('AVFOUNDATION',1).device is a
    assert make_camera_controls('AVFOUNDATION',2).observe(0)['status']=='unsupported'
    monkeypatch.setattr(cv2,'__version__','4.8.0')
    assert make_camera_controls('AVFOUNDATION',0).observe(0)['status']=='unsupported'
