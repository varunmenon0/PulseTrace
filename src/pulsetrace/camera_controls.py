"""Capability-checked macOS camera locks, separate from pulse estimation.

OpenCV AVFoundation exposes capture size/FPS, but not these mode controls.
Device selection follows its video+muxed, uniqueID-sorted enumeration.
"""
from copy import deepcopy
import sys


class UnavailableControls:
    def __init__(self, reason, *, policy='auto-lock'):
        self.report = dict(policy=policy, status='off' if policy=='off' else 'unsupported', reason=reason,
                           controls={}, adjusting=False)

    def observe(self, now): return deepcopy(self.report)
    def request_lock(self, now): return self.observe(now)
    def restore(self): pass


class AVFoundationControls:
    def __init__(self, device, framework):
        self.device = device
        self.specs = {
            'exposure': ('exposureMode', 'setExposureMode_', 'isExposureModeSupported_',
                         framework.AVCaptureExposureModeLocked, 'isAdjustingExposure'),
            'white_balance': ('whiteBalanceMode', 'setWhiteBalanceMode_', 'isWhiteBalanceModeSupported_',
                              framework.AVCaptureWhiteBalanceModeLocked, 'isAdjustingWhiteBalance'),
            'focus': ('focusMode', 'setFocusMode_', 'isFocusModeSupported_',
                      framework.AVCaptureFocusModeLocked, 'isAdjustingFocus')}
        self.original = {}
        self.changed = set()
        self.requested_at = None
        self.verified_since = {}
        self.report = dict(policy='auto-lock', status='automatic', reason=None, adjusting=False,
            device_name=str(device.localizedName()), device_id=str(device.uniqueID()), controls={})
        for name, (getter, _, supported, locked, _) in self.specs.items():
            try:
                self.original[name] = int(getattr(device, getter)())
                supported = bool(getattr(device, supported)(locked))
                self.report['controls'][name] = dict(supported=supported,
                    original_mode=self.original[name], requested_mode=int(locked),
                    status='automatic' if supported else 'unsupported', observed_mode=self.original[name])
            except Exception as exc:
                self.report['controls'][name] = dict(supported=False,status='unsupported',reason=str(exc))

    def request_lock(self, now):
        if self.requested_at is not None:
            return self.observe(now)
        self.requested_at = now
        acquired = False
        try:
            result = self.device.lockForConfiguration_(None)
            acquired = bool(result[0] if isinstance(result, tuple) else result)
            if not acquired:
                raise RuntimeError('Camera configuration lock was denied')
            for name, (_, setter, _, locked, _) in self.specs.items():
                item = self.report['controls'][name]
                if not item['supported']: continue
                try:
                    # Remember before mutation so a partial setter failure is restored.
                    self.changed.add(name)
                    getattr(self.device, setter)(locked)
                    item['status'] = 'verifying'
                except Exception as exc:
                    item.update(status='failed', reason=str(exc))
        except Exception as exc:
            self.report.update(status='failed',reason=str(exc))
            for item in self.report['controls'].values():
                if item['supported']: item.update(status='failed',reason=str(exc))
        finally:
            if acquired: self.device.unlockForConfiguration()
        return self.observe(now)

    def observe(self, now):
        adjusting = False
        for name, (getter, _, _, locked, adjustment) in self.specs.items():
            item = self.report['controls'][name]
            if not item['supported']: continue
            try:
                mode = int(getattr(self.device, getter)())
                busy = bool(getattr(self.device, adjustment)())
                item.update(observed_mode=mode, adjusting=busy)
                adjusting |= busy
                if self.requested_at is not None and item['status']!='failed':
                    if mode==locked and not busy:
                        self.verified_since.setdefault(name, now)
                        item['status']='locked' if now-self.verified_since[name]>=.5 else 'verifying'
                    else:
                        self.verified_since.pop(name,None)
                        item['status']='changed' if item['status']=='locked' else 'verifying'
            except Exception as exc:
                item.update(status='unverified',reason=str(exc))
        self.report['adjusting'] = adjusting
        if self.requested_at is not None:
            items=[i for i in self.report['controls'].values() if i['supported']]
            if not items: status='unsupported'
            elif all(i['status']=='failed' for i in items):status='failed'
            elif all(i['status']=='locked' for i in items):
                status='locked' if len(items)==3 else 'partially_locked'
            elif any(i['status']=='changed' for i in items): status='changed'
            elif now-self.requested_at<2: status='verifying'
            else: status='unverified'
            self.report['status']=status
        return deepcopy(self.report)

    def restore(self):
        if not self.changed:return
        result=self.device.lockForConfiguration_(None)
        acquired=bool(result[0] if isinstance(result,tuple) else result)
        if not acquired: raise RuntimeError('Could not restore original camera modes')
        failures=[]
        try:
            for name in self.changed:
                try:
                    getter,setter,*_=self.specs[name]
                    getattr(self.device,setter)(self.original[name])
                    if int(getattr(self.device,getter)())!=self.original[name]:
                        raise RuntimeError('Original mode was not restored')
                except Exception as exc:failures.append(f'{name}: {exc}')
        finally:self.device.unlockForConfiguration()
        if failures:raise RuntimeError('; '.join(failures))


def make_camera_controls(backend, index, *, policy='auto-lock'):
    if policy=='off':return UnavailableControls(None,policy='off')
    if sys.platform!='darwin' or backend!='AVFOUNDATION':
        return UnavailableControls('Native camera locks are currently available only with macOS AVFoundation')
    try:
        import AVFoundation as av
        devices = list(av.AVCaptureDevice.devicesWithMediaType_(av.AVMediaTypeVideo))
        devices += list(av.AVCaptureDevice.devicesWithMediaType_(av.AVMediaTypeMuxed))
        if len(devices)>1:
            import cv2
            if not cv2.__version__.startswith('4.14.'):
                return UnavailableControls('Multiple cameras: device ordering is verified only for OpenCV 4.14')
        devices.sort(key=lambda d:str(d.uniqueID()))
        if not 0<=index<len(devices):
            return UnavailableControls('Camera enumeration changed; no device was configured')
        return AVFoundationControls(devices[index],av)
    except Exception as exc:
        return UnavailableControls('Native camera controls unavailable: '+str(exc))
