from dataclasses import replace
import json

import numpy as np
import pytest

from pulsetrace.scan_preparation import ScanPreparation
from pulsetrace.streaming import PulseStream
from pulsetrace.live import configuration, replay_samples, verify_batch
from pulsetrace.sample_archive import SampleWriter
from test_face_skin_live import paired_samples, CONFIG


def advance_preparation(prep,sample,end,controls,request):
    for t in np.arange(0,end,.1):
        assert not prep.update(replace(sample,time=float(t)),controls,request)


def test_preparation_waits_for_face_then_native_verification_without_using_bpm():
    prep=ScanPreparation(3);sample=next(paired_samples());requests=[]
    missing=replace(sample,face_skin=dict(status='unavailable',reason='face_not_tracked'))
    assert not prep.update(missing,dict(status='automatic'),lambda:requests.append(True))
    advance_preparation(prep,sample,3,dict(status='automatic'),lambda:requests.append(True))
    assert not prep.update(replace(sample,time=3),dict(status='automatic'),lambda:requests.append(True))
    assert requests==[True]
    assert not prep.update(replace(sample,time=3.2),dict(status='verifying'),lambda:requests.append(True))
    assert not prep.update(replace(sample,time=3.3),dict(status='locked',observed_at_s=3.4),lambda:requests.append(True))
    assert prep.update(replace(sample,time=3.5),dict(status='locked',observed_at_s=3.4),lambda:requests.append(True))
    assert requests==[True]


@pytest.mark.parametrize('status',['unsupported','off','failed','unverified','partially_locked'])
def test_unsupported_or_unverified_controls_do_not_block_measurement_forever(status):
    prep=ScanPreparation(3);sample=next(paired_samples())
    advance_preparation(prep,sample,3,dict(status=status),lambda:None)
    assert not prep.update(replace(sample,time=3),dict(status=status),lambda:None)
    assert prep.update(replace(sample,time=3.1),dict(status=status),lambda:None)


def test_continuously_adjusting_camera_has_bounded_automatic_fallback():
    prep=ScanPreparation(3);sample=next(paired_samples())
    def forbidden():pytest.fail('An adjusting camera must not be frozen')
    advance_preparation(prep,sample,8,dict(status='automatic',adjusting=True),forbidden)
    assert prep.update(replace(sample,time=8),dict(status='automatic',adjusting=True),forbidden)
    assert prep.phase=='ready_automatic'


def test_preparation_restarts_after_a_capture_gap_or_format_reset():
    prep=ScanPreparation(3);sample=next(paired_samples());requests=[]
    advance_preparation(prep,sample,2,dict(status='automatic'),lambda:requests.append(True))
    assert not prep.update(replace(sample,time=5),dict(status='automatic'),lambda:requests.append(True))
    assert prep.face_since==5 and not requests
    assert not prep.update(replace(sample,time=5.1,reset_reason='camera_format_change'),
                           dict(status='automatic'),lambda:requests.append(True))
    assert prep.face_since==5.1 and not requests


def test_progress_is_separate_from_signal_quality_and_waits_for_completed_analysis():
    prep=ScanPreparation(0);engine=PulseStream(primary_source='face-skin',step_seconds=2)
    data=list(paired_samples())
    for s in data:
        engine.push(s)
        view=prep.presentation(engine,s.time,dict(status='unsupported'))
        assert 0<=view['progress_percent']<=100
        if s.time<12.5:assert view['progress_percent']<100
    assert view['progress_percent']==100 and view['first_analysis_complete']


def test_collection_progress_stops_with_frames_and_stall_message_is_preserved(monkeypatch):
    from pulsetrace.live import preview_frame
    import pulsetrace.demo_layout as layout
    prep=ScanPreparation(0);engine=PulseStream(primary_source='face-skin',step_seconds=2)
    data=list(paired_samples())[:30]
    for sample in data:engine.push(sample)
    before=prep.presentation(engine,data[-1].time,dict(status='off'))
    after=prep.presentation(engine,30,dict(status='off'))
    assert before['progress_percent']==after['progress_percent']<100
    state=engine.state(30);state['scan']=after
    messages=[]
    monkeypatch.setattr(layout,'text',lambda draw,message,*a,**k:messages.append(message))
    preview_frame(np.zeros((240,320,3),np.uint8),None,state,30)
    assert 'Camera paused · reading cleared' in messages
    assert 'Hold still · collecting signal' not in messages


def test_two_second_updates_preserve_window_length_and_legacy_common_windows(tmp_path):
    data=list(paired_samples())
    legacy=PulseStream(primary_source='face-skin',agreement_policy='flag')
    fast=PulseStream(primary_source='face-skin',agreement_policy='flag',step_seconds=2)
    old=[r.to_dict() for s in data for r in legacy.push(s)]
    readings=[r for s in data for r in fast.push(s)];new=[r.to_dict() for r in readings]
    assert len(old)==2 and len(new)==4
    assert new[0]==old[0] and new[3]==old[1]
    assert all(r['end_s']-r['start_s']==12 for r in new)
    assert np.diff([r['start_s'] for r in new]).tolist()==[2,2,2]
    assert verify_batch({0:data},readings,fast)['passed']
    path=tmp_path/'samples.jsonl'
    with SampleWriter(path,dict(configuration=configuration(fast),face_skin_diagnostic=CONFIG)) as writer:
        for s in data:writer.write(s)
    result=replay_samples(path,tmp_path/'replayed',verify=True)
    assert result['finalized_windows']==4 and result['batch_parity']['passed']
    events=[json.loads(l) for l in (tmp_path/'replayed/stream.jsonl').read_text().splitlines()]
    assert [r for r in events if r['type']=='window']==json.loads(json.dumps(new))
    assert replay_samples(path,tmp_path/'six',step_seconds=6,verify=True)['finalized_windows']==2


@pytest.mark.parametrize('flags',[['--prepare-seconds','nan'],['--prepare-seconds','-1'],['--prepare-seconds','0'],['--update-seconds','1']])
def test_invalid_capture_settings_fail_before_opening_a_camera(flags,monkeypatch):
    from pulsetrace.cli import main
    import pulsetrace.tracking
    monkeypatch.setattr(pulsetrace.tracking,'FaceTracker',lambda *a:pytest.fail('Camera must not open'))
    with pytest.raises(SystemExit):main(['webcam','--model','missing.task',*flags])
