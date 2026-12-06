"""Small capture preparation state machine; no heart-rate priors or new gates."""
import numpy as np
from .regions import REGIONS


class ScanPreparation:
    def __init__(self, seconds=3.):
        self.seconds=seconds
        self.face_since=None
        self.last_time=None
        self.lock_requested=False
        self.ready=seconds==0
        self.phase='ready' if self.ready else 'positioning'

    def update(self, sample, controls, request_lock):
        if self.ready:return True
        if self.last_time is not None and (sample.time-self.last_time>.25 or sample.time<=self.last_time):
            self.face_since=None
        if sample.reset_reason is not None:self.face_since=None
        self.last_time=sample.time
        tracked=sum(sample.pixels[n]>0 and np.isfinite(sample.rgb[n]).all() and (sample.rgb[n]>0).all()
                    for n in REGIONS)>=2
        if not tracked or (sample.face_skin is not None and sample.face_skin['status']!='available'):
            self.face_since=None
            self.phase='positioning'
            return False
        if self.face_since is None:self.face_since=sample.time
        elapsed=sample.time-self.face_since
        if elapsed<self.seconds:
            self.phase='settling'
            return False
        if not self.lock_requested:
            # Give automatic settings bounded time to settle; never freeze an
            # indefinitely adjusting camera merely to reach a progress target.
            if controls.get('adjusting') and elapsed<self.seconds+5:
                self.phase='settling'
                return False
            if controls.get('adjusting'):
                self.phase='ready_automatic'
                self.ready=True
                return True
            request_lock()
            self.lock_requested=True
            self.phase='locking'
            return False
        if controls.get('status') in ('initializing','automatic','verifying'):
            self.phase='locking'
            return False
        if controls.get('status') in ('locked','partially_locked') and sample.time<controls.get('observed_at_s',sample.time):
            return False
        self.phase='ready'
        self.ready=True
        return True

    def presentation(self, engine, now, controls):
        if not self.ready:
            elapsed=0 if self.face_since is None else max(0,now-self.face_since)
            percent=min(20,round(20*elapsed/max(self.seconds,.001)))
            message='Position your face in view' if self.phase=='positioning' else \
                'Checking camera settings' if self.phase=='locking' else 'Hold still · letting the camera settle'
        else:
            elapsed=0 if engine.origin is None else max(0,min(now,engine.last_time)-engine.origin)
            percent=100 if engine.finalized_windows else min(99,20+int(80*elapsed/12.5))
            message='Hold still · collecting signal' if not engine.finalized_windows else None
        status=controls.get('status','unsupported')
        label=dict(locked='Camera settings locked',partially_locked='Available camera controls locked',
            unsupported='Camera controls unavailable · automatic mode',off='Camera controls off',
            unverified='Camera locks not verified',changed='Camera settings changed',
            failed='Camera locks unavailable').get(status,'Preparing camera settings')
        if self.phase=='ready_automatic':label='Camera still adjusting · automatic mode'
        return dict(phase=self.phase,progress_percent=percent,message=message,controls_label=label,
                    first_analysis_complete=bool(engine.finalized_windows))
