from dataclasses import replace
import json
import queue
import threading

import numpy as np
import pytest

from pulsetrace.cli import main
from pulsetrace.live import configuration,preview_frame,replay_samples,verify_batch
from pulsetrace.sample_archive import SampleWriter
from pulsetrace.streaming import PulseStream
from test_face_skin_live import paired_samples,CONFIG
from test_streaming import samples


@pytest.mark.parametrize('policy',['full','continuous'])
def test_explicit_source_uses_skin_without_changing_patch_measurements(policy):
    data=list(paired_samples())
    original=PulseStream(window_policy=policy)
    selected=PulseStream(primary_source='face-skin',window_policy=policy,agreement_policy='flag',comparison_diagnostics=True)
    baseline=[r for s in data for r in original.push(s)]
    actual=[r for s in data for r in selected.push(s)]
    assert len(actual)==len(baseline)==2
    for a,b in zip(actual,baseline):
        row=a.to_dict();q=row['quality']
        assert a.bpm==pytest.approx(90,abs=1) and b.bpm==pytest.approx(72,abs=1)
        assert row['bpm']==a.bpm and a.support==('face_skin',)
        assert q['primary_source']=='face-skin'
        assert q['patch_comparison']['bpm']==b.bpm
        assert q['pulse_methods']==b.to_dict()['quality']['pulse_methods']
        assert q['face_skin_pos']==b.to_dict()['quality']['face_skin_pos']
        assert q['method_agreement']['source']=='face-skin'
        assert q['method_agreement']['status']=='agreement'
        assert a.analysis_start_s==q['face_skin_pos']['analysis_start_s']
        assert a.analysis_end_s==q['face_skin_pos']['analysis_end_s']
    assert verify_batch({0:data},actual,selected)['passed']
    assert selected.state()['primary_source']=='face-skin'
    assert selected.state(data[-1].time+1)['bpm'] is None


def test_skin_method_disagreement_withholds_display_and_keeps_raw_candidate(monkeypatch):
    import pulsetrace.face_skin as skin
    original=skin.compare_window
    def compare(*args,**kwargs):
        result=original(*args,**kwargs)
        if kwargs.get('method')=='green':result['bpm']=110.
        return result
    monkeypatch.setattr(skin,'compare_window',compare)
    engine=PulseStream(primary_source='face-skin',agreement_policy='flag',comparison_diagnostics=True)
    for s in paired_samples():engine.push(s)
    row=engine.latest.to_dict()
    assert row['status']=='uncertain' and row['bpm'] is None
    assert row['raw_bpm']==pytest.approx(90,abs=1)
    assert row['quality']['method_agreement']['green_bpm']==110.
    assert row['quality']['patch_comparison']['bpm']==pytest.approx(72,abs=1)
    assert engine.state()['bpm'] is None and engine.uncertain_windows==2


@pytest.mark.parametrize('problem',['missing','flat','motion'])
def test_rejected_skin_never_falls_back_to_patches(problem):
    engine=PulseStream(primary_source='face-skin',comparison_diagnostics=True)
    for sample in paired_samples():
        if problem=='missing' and 5<sample.time<5.1:
            sample=replace(sample,face_skin=None)
        if problem=='flat':sample.face_skin['rgb'][:]=100
        if problem=='motion':
            for name in ('left_cheek','right_cheek'):sample.geometry[name][2]=.1
        result=engine.push(sample)
        if result:
            row=result[0].to_dict()
            assert row['bpm'] is None
            assert row['unavailable_reason']==dict(missing='missing_face_skin_samples',
                flat='spectral_rejection',motion='original_quality_exclusions')[problem]
            if problem!='motion':assert row['quality']['patch_comparison']['bpm'] is not None
            break


def test_missing_current_skin_clears_previous_reading_and_preview(monkeypatch):
    engine=PulseStream(primary_source='face-skin')
    data=list(paired_samples())
    for sample in data:engine.push(sample)
    assert engine.state()['bpm'] is not None
    sample=next(samples(1/30,origin=20.))
    engine.push(sample)
    state=engine.state()
    assert state['bpm'] is None and state['latest_window'] is None
    import pulsetrace.demo_layout as layout
    messages=[]
    monkeypatch.setattr(layout,'text',lambda draw,message,*args,**kwargs:messages.append(message))
    preview_frame(np.zeros((240,320,3),np.uint8),None,state,20.)
    assert 'Estimated heart rate' in messages
    assert 'Signal quality' in messages
    assert not any('BPM' in m for m in messages)


def test_archive_restores_source_and_can_explicitly_return_to_patches(tmp_path):
    engine=PulseStream(primary_source='face-skin',agreement_policy='flag')
    data=list(paired_samples());path=tmp_path/'samples.jsonl';expected=[]
    with SampleWriter(path,dict(configuration=configuration(engine),face_skin_diagnostic=dict(CONFIG,use='primary'),synthetic=True)) as writer:
        for sample in data:writer.write(sample);expected.extend(engine.push(sample))
    result=replay_samples(path,tmp_path/'restored',verify=True)
    assert result['estimated_windows']==2 and result['batch_parity']['passed']
    assert result['face_skin_diagnostic']['applied_to_primary'] is True
    events=[json.loads(l) for l in (tmp_path/'restored/stream.jsonl').read_text().splitlines()]
    assert [e for e in events if e['type']=='window']==json.loads(json.dumps([r.to_dict() for r in expected]))
    replay_samples(path,tmp_path/'patches',primary_source='patches',verify=True)
    events=[json.loads(l) for l in (tmp_path/'patches/stream.jsonl').read_text().splitlines()]
    assert events[0]['face_skin_diagnostic']['use']=='diagnostic_only'
    assert all(e['bpm']==pytest.approx(72,abs=1) for e in events if e['type']=='window')


def test_legacy_archive_cannot_invent_face_skin_samples(tmp_path):
    path=tmp_path/'samples.jsonl'
    with SampleWriter(path,dict(configuration=configuration(PulseStream()))) as writer:
        for sample in samples(13):writer.write(sample)
    with pytest.raises(ValueError,match='requires an archive recorded with larger-face samples'):
        replay_samples(path,tmp_path/'missing',primary_source='face-skin')
    assert not (tmp_path/'missing').exists()


@pytest.mark.parametrize('command',[['webcam','--model','missing.task'],['replay','missing.mp4','--model','missing.task']])
def test_incompatible_method_fails_before_loading_tracker(command,monkeypatch):
    import pulsetrace.tracking
    monkeypatch.setattr(pulsetrace.tracking,'FaceTracker',lambda *a:pytest.fail('Tracker must not open'))
    with pytest.raises(SystemExit):main([*command,'--primary-source','face-skin','--method','green'])


def test_headless_camera_mode_records_skin_automatically_without_opening_hardware(tmp_path,monkeypatch,capsys):
    import pulsetrace.capture
    import pulsetrace.tracking
    import pulsetrace.live as live
    class Tracker:
        def __init__(self,*args):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
    class Camera:
        def __init__(self,tracker,sampler,**kwargs):
            assert sampler.face_skin_diagnostic is True
            self.queue=queue.Queue();data=list(paired_samples())
            for s in data:self.queue.put(s)
            self.frames=len(data);self.dropped_samples=0;self.error=None
            self.started=live.time.monotonic()-data[-1].time
            self.done=threading.Event();self.done.set()
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def statistics(self):return dict(backend='mock')
    monkeypatch.setattr(pulsetrace.capture,'CameraSession',Camera)
    monkeypatch.setattr(pulsetrace.tracking,'FaceTracker',Tracker)
    assert main(['webcam','--model','fixture.task','--no-preview','--primary-source','face-skin','--output',str(tmp_path)])==0
    header=json.loads((tmp_path/'samples.jsonl').read_text().splitlines()[0])
    assert header['schema_version']==3
    assert header['metadata']['configuration']['primary_source']=='face-skin'
    assert header['metadata']['face_skin_diagnostic']['use']=='primary'
    summary=json.loads((tmp_path/'stream-summary.json').read_text())
    assert summary['face_skin_diagnostic']['applied_to_primary'] is True
    replayed=replay_samples(tmp_path/'samples.jsonl',tmp_path/'replay',verify=True)
    assert replayed['estimated_windows']==summary['estimated_windows']==3
    assert header['metadata']['configuration']['step_seconds']==2
    assert summary['preparation_samples']+summary['saved_samples']==summary['sampled_frames']
    capsys.readouterr()


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError,match='primary source'):PulseStream(primary_source='automatic')
    with pytest.raises(ValueError,match='requires --method pos'):PulseStream(primary_source='face-skin',method='green')
