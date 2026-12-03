import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from pulsetrace.live import configuration
from pulsetrace.sample_archive import SampleWriter
from pulsetrace.streaming import PulseStream
from test_face_skin_live import paired_samples,CONFIG


@pytest.fixture
def recorder(monkeypatch):
    path=Path(__file__).parents[1]/'scripts/record_lighting_comparison.py'
    monkeypatch.syspath_prepend(str(path.parent))
    spec=importlib.util.spec_from_file_location('lighting_recorder',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def fake_capture(model,folder,camera,*,end=59.9,interrupted=False):
    sample=next(paired_samples());sample.time=end
    with SampleWriter(folder/'samples.jsonl',dict(face_skin_diagnostic=CONFIG)) as writer:writer.write(sample)
    return dict(interrupted=interrupted)


def test_recorder_runs_off_on_off_and_keeps_optional_reference_separate(recorder,tmp_path):
    model=tmp_path/'fixture.task';model.write_bytes(b'fixture')
    answers=iter(['bounced off wall','','60','','','','-1','invalid','61'])
    calls=[]
    def capture(model,folder,camera):
        calls.append((folder.name,camera));return fake_capture(model,folder,camera)
    manifest=recorder.record(model,tmp_path/'capture',ask=lambda prompt:next(answers),capture=capture)
    assert calls==[('a1',0),('b',0),('a2',0)]
    assert manifest['status']=='recorded'
    assert [c['flashlight'] for c in manifest['conditions']]==['off','on','off']
    assert [c['manual_average_bpm'] for c in manifest['conditions']]==[60.,None,61.]
    assert manifest['flashlight_placement']=='bounced off wall'


@pytest.mark.parametrize('problem',['short','interrupted'])
def test_incomplete_recording_stops_before_next_condition(recorder,tmp_path,problem):
    model=tmp_path/'fixture.task';model.write_bytes(b'fixture');folder=tmp_path/'capture';calls=[]
    def capture(model,out,camera):
        calls.append(out.name)
        return fake_capture(model,out,camera,end=10. if problem=='short' else 59.9,interrupted=problem=='interrupted')
    with pytest.raises(ValueError,match='stopped early'):
        recorder.record(model,folder,ask=lambda prompt:'',capture=capture)
    saved=json.loads((folder/'comparison.json').read_text())
    assert saved['status']=='failed' and saved['conditions'][0]['status']=='incomplete'
    assert calls==['a1'] and (folder/'a1/samples.jsonl').exists()
    assert saved['conditions'][1]['status']=='pending'


def test_existing_output_is_preserved_and_no_camera_is_opened(recorder,tmp_path):
    model=tmp_path/'fixture.task';model.write_bytes(b'fixture');folder=tmp_path/'capture';folder.mkdir()
    (folder/'keep.txt').write_text('original')
    with pytest.raises(FileExistsError):
        recorder.record(model,folder,ask=lambda p:pytest.fail('Must fail before prompts'),capture=lambda *a:pytest.fail('Camera must stay closed'))
    assert (folder/'keep.txt').read_text()=='original'


def test_capture_wrapper_forwards_the_fixed_settings_without_real_hardware(recorder,tmp_path,monkeypatch):
    import pulsetrace.tracking
    import pulsetrace.live
    class Tracker:
        def __init__(self,model):assert model==tmp_path/'fixture.task'
        def __enter__(self):return self
        def __exit__(self,*args):pass
    options=[]
    def webcam(tracker,output,**kwargs):options.append(kwargs);return {'fixture':True}
    monkeypatch.setattr(pulsetrace.tracking,'FaceTracker',Tracker)
    monkeypatch.setattr(pulsetrace.live,'webcam',webcam)
    assert recorder.capture_in_process(tmp_path/'fixture.task',tmp_path/'a1',0)=={'fixture':True}
    assert options[0]==dict(device=0,seconds=60,preview=True,capture_size=(640,480),primary_source='face-skin',
        method='pos',consensus='patch',sampling='fractional',window_policy='continuous',agreement_policy='flag',
        min_peak_fraction=.35,background_roi=[.02,.02,.12,.12],tracking_diagnostics=True)


def test_cancel_before_first_run_leaves_no_capture(recorder,tmp_path):
    model=tmp_path/'fixture.task';model.write_bytes(b'fixture');folder=tmp_path/'capture'
    def cancelled(prompt):raise EOFError
    with pytest.raises(EOFError):recorder.record(model,folder,ask=cancelled,capture=lambda *a:pytest.fail('Camera must stay closed'))
    assert json.loads((folder/'comparison.json').read_text())['status']=='interrupted'
    assert not (folder/'a1').exists()


def test_camera_worker_is_an_isolated_process_and_never_opens_preview_in_parent(recorder,tmp_path,monkeypatch):
    from types import SimpleNamespace
    out=tmp_path/'run with spaces';seen=[]
    def worker(command,**kwargs):
        seen.append((command,kwargs));out.mkdir();(out/'stream-summary.json').write_text('{"interrupted": false}')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(recorder.subprocess,'run',worker)
    monkeypatch.setattr(recorder,'capture_in_process',lambda *a:pytest.fail('Parent must never own the preview'))
    assert recorder.capture_session(tmp_path/'model with spaces.task',out,1)=={'interrupted':False}
    command,options=seen[0]
    assert command[0]==recorder.sys.executable and '--capture-only' in command
    assert command[command.index('--output')+1]==str(out.resolve())
    assert command[command.index('--camera')+1]=='1'
    assert options==dict(stdin=recorder.subprocess.DEVNULL,check=False,timeout=120)


@pytest.mark.parametrize('problem',['exit','timeout','no_summary'])
def test_failed_worker_preserves_its_files_and_does_not_claim_completion(recorder,tmp_path,monkeypatch,problem):
    from types import SimpleNamespace
    out=tmp_path/'capture'
    def worker(command,**kwargs):
        out.mkdir();(out/'keep.txt').write_text('saved data')
        if problem=='timeout':raise recorder.subprocess.TimeoutExpired(command,120)
        return SimpleNamespace(returncode=-9 if problem=='exit' else 0)
    monkeypatch.setattr(recorder.subprocess,'run',worker)
    with pytest.raises(OSError):recorder.capture_session(tmp_path/'model.task',out,0)
    assert (out/'keep.txt').read_text()=='saved data'


def test_real_subprocess_handoff_without_camera_or_preview(recorder,tmp_path,monkeypatch):
    worker=tmp_path/'worker with spaces.py'
    worker.write_text('import json,os,sys\nfrom pathlib import Path\np=Path(sys.argv[sys.argv.index("--output")+1]);p.mkdir()\n(p/"stream-summary.json").write_text(json.dumps({"pid":os.getpid(),"stdin":sys.stdin.read()}))\n')
    monkeypatch.setattr(recorder,'__file__',str(worker))
    result=recorder.capture_session(tmp_path/'model.task',tmp_path/'child',0)
    import os
    assert result['pid']!=os.getpid() and result['stdin']==''


def resumable_fixture(recorder,tmp_path):
    import hashlib
    model=tmp_path/'fixture.task';model.write_bytes(b'fixture');root=tmp_path/'comparison';root.mkdir()
    protocol=json.loads(recorder.PROTOCOL.read_text());folder=root/'a1'
    meta=dict(mode='webcam',synthetic=False,sampling='fractional',configuration=configuration(PulseStream(primary_source='face-skin',agreement_policy='flag')),
        capture_resolution=dict(requested=[640,480]),face_skin_diagnostic=dict(CONFIG,use='primary'),
        background_reference=dict(roi=[.02,.02,.12,.12]),tracking_diagnostics=dict(file='tracking.jsonl'))
    with SampleWriter(folder/'samples.jsonl',meta) as writer:
        sample=next(paired_samples());sample.time=59.9
        sample.background=dict(status='available',reason=None,rgb=np.full(3,100.),pixels=400,bounds=[0,0,20,20])
        writer.write(sample)
    (folder/'tracking.jsonl').write_text('fixture numeric observations\n')
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    summary=dict(type='summary',mode='webcam',interrupted=False,saved_samples=1,finalized_windows=0,
        tracking_diagnostics=dict(samples_sha256=digest(folder/'samples.jsonl'),log_sha256=digest(folder/'tracking.jsonl')),
        capture_timing=dict(latest_frame_shape=[480,640,3],latest_processing_frame_shape=[480,640,3]))
    (folder/'stream-summary.json').write_text(json.dumps(summary))
    (folder/'stream.jsonl').write_text(json.dumps(summary)+'\n')
    manifest=dict(version=1,status='recording',created_utc='fixture',protocol=protocol,
        protocol_sha256=digest(recorder.PROTOCOL),model_sha256=digest(model),camera=0,recorder_sha256='original recorder',
        flashlight_placement='face',conditions=[dict(id='a1',flashlight='off',status='complete',sample_archive_sha256=digest(folder/'samples.jsonl')),
            dict(id='b',flashlight='on',status='pending'),dict(id='a2',flashlight='off',status='pending')])
    recorder.save_manifest(root,manifest)
    return model,root,manifest


@pytest.mark.parametrize('journal_state',['complete','recording'])
def test_resume_keeps_completed_recording_and_runs_only_remaining_conditions(recorder,tmp_path,journal_state):
    model,root,manifest=resumable_fixture(recorder,tmp_path)
    manifest['conditions'][0]['status']=journal_state
    if journal_state=='recording':manifest['conditions'][0].pop('sample_archive_sha256')
    recorder.save_manifest(root,manifest)
    before={p.name:p.read_bytes() for p in (root/'a1').iterdir()};calls=[]
    answers=iter(['60','','','',''])
    def capture(model,out,camera):calls.append(out.name);return fake_capture(model,out,camera)
    result=recorder.record(model,root,resume=True,ask=lambda prompt:next(answers),capture=capture)
    assert calls==['b','a2'] and result['status']=='recorded'
    assert {p.name:p.read_bytes() for p in (root/'a1').iterdir()}==before
    assert result['conditions'][0]['manual_average_bpm']==60.
    assert result['recorder_sha256']=='original recorder' and len(result['resumes'])==1


@pytest.mark.parametrize('problem',['model','archive','tracking','partial','code','order'])
def test_unsafe_resume_stops_before_any_recording_or_manifest_changes(recorder,tmp_path,problem):
    model,root,manifest=resumable_fixture(recorder,tmp_path)
    if problem=='model':model.write_bytes(b'changed')
    elif problem=='archive':
        p=root/'a1/samples.jsonl';p.write_text(p.read_text()+'\n')
    elif problem=='tracking':(root/'a1/tracking.jsonl').write_text('changed')
    elif problem=='partial':(root/'b').mkdir()
    elif problem=='code':
        p=root/'a1/samples.jsonl';rows=p.read_text().splitlines();header=json.loads(rows[0]);header['provenance']['versions']['pulsetrace']='changed'
        rows[0]=json.dumps(header);p.write_text('\n'.join(rows)+'\n')
        import hashlib
        manifest['conditions'][0]['sample_archive_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    else:manifest['conditions'].reverse()
    recorder.save_manifest(root,manifest);before=(root/'comparison.json').read_bytes()
    with pytest.raises(ValueError):
        recorder.record(model,root,resume=True,ask=lambda p:pytest.fail('Must reject before prompts'),capture=lambda *a:pytest.fail('Camera must stay closed'))
    assert (root/'comparison.json').read_bytes()==before


def comparison_fixture(recorder,tmp_path):
    import hashlib
    manifest=dict(status='recorded',protocol=json.loads(recorder.PROTOCOL.read_text()),protocol_sha256='fixture',
                  flashlight_placement='synthetic fixture only',conditions=[])
    for i,(name,state) in enumerate(recorder.CONDITIONS):
        folder=tmp_path/name;engine=PulseStream(primary_source='face-skin',agreement_policy='flag');rows=[]
        meta=dict(mode='webcam',synthetic=True,sampling='fractional',configuration=configuration(engine),
            face_skin_diagnostic=dict(CONFIG,use='primary'),capture_resolution=dict(requested=[640,480]),
            background_reference=dict(roi=[.02,.02,.12,.12]),tracking_diagnostics=dict(file='tracking.jsonl',configuration=dict(version=1)))
        observations=[]
        with SampleWriter(folder/'samples.jsonl',meta) as writer:
            for sample in paired_samples():
                sample.time+=i*.001
                sample.background=dict(status='available',reason=None,rgb=np.full(3,100.),pixels=400,bounds=[0,0,20,20])
                writer.write(sample);rows.extend(r.to_dict() for r in engine.push(sample))
                observations.append(dict(type='tracking_observation',time_s=sample.time,
                    status='unavailable',reason='fixture_only',regions={}))
        (folder/'stream.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        tracking=[dict(type='tracking_session',configuration=dict(version=1)),*observations]
        (folder/'tracking.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in tracking))
        tracking_hash=hashlib.sha256((folder/'tracking.jsonl').read_bytes()).hexdigest()
        sample_hash=hashlib.sha256((folder/'samples.jsonl').read_bytes()).hexdigest()
        (folder/'stream-summary.json').write_text(json.dumps(dict(finalized_windows=len(rows),capture_timing=dict(
            latest_frame_shape=[480,640,3],latest_processing_frame_shape=[480,640,3]),
            tracking_diagnostics=dict(log_sha256=tracking_hash,samples_sha256=sample_hash))))
        manifest['conditions'].append(dict(id=name,flashlight=state,status='complete',manual_average_bpm=None,
            sample_archive_sha256=hashlib.sha256((folder/'samples.jsonl').read_bytes()).hexdigest()))
    recorder.save_manifest(tmp_path,manifest)
    return manifest


def test_comparison_keeps_conditions_separate_and_calls_aligned_audits(recorder,tmp_path):
    comparison_fixture(recorder,tmp_path);calls=[]
    def lighting(source,events,out):
        calls.append(source.parent.name)
        return recorder.lighting_audit(source,events,out)
    result=recorder.compare(tmp_path,lighting=lighting)
    assert calls==['a1','b','a2']
    assert [r['finalized_windows'] for r in result['conditions']]==[2,2,2]
    assert result['settings']['synthetic'] is True
    assert all(r['manual_average_bpm'] is None for r in result['conditions'])
    assert all(r['face_replay_identical'] for r in result['conditions'])
    assert all(r['background_observations']=={'no_overlap_observed':2} for r in result['conditions'])
    for name,state in recorder.CONDITIONS:
        audit=json.loads((tmp_path/'analysis'/name/'lighting/lighting-audit.json').read_text())
        assert all(w['background_analysis_grid_verified'] for w in audit['windows'])
    assert json.loads((tmp_path/'comparison.json').read_text())['status']=='complete'


@pytest.mark.parametrize('problem',['dimensions','threshold','incomplete','duplicate','changed'])
def test_incompatible_comparison_fails_before_analysis(recorder,tmp_path,problem):
    manifest=comparison_fixture(recorder,tmp_path)
    if problem=='dimensions':
        p=tmp_path/'b/stream-summary.json';s=json.loads(p.read_text());s['capture_timing']['latest_frame_shape']=[1080,1920,3];p.write_text(json.dumps(s))
    elif problem=='threshold':
        for name,state in recorder.CONDITIONS:
            p=tmp_path/name/'samples.jsonl';rows=p.read_text().splitlines();h=json.loads(rows[0]);h['metadata']['configuration']['min_peak_fraction']=.30
            rows[0]=json.dumps(h);p.write_text('\n'.join(rows)+'\n')
            import hashlib
            next(r for r in manifest['conditions'] if r['id']==name)['sample_archive_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    elif problem=='incomplete':manifest['conditions'][2]['status']='incomplete'
    elif problem=='duplicate':manifest['conditions'][2]['sample_archive_sha256']=manifest['conditions'][0]['sample_archive_sha256']
    else:
        p=tmp_path/'b/samples.jsonl';p.write_text(p.read_text()+'\n')
    recorder.save_manifest(tmp_path,manifest)
    with pytest.raises(ValueError):
        recorder.compare(tmp_path,lighting=lambda *a:pytest.fail('Must reject before analysis'))
    assert not (tmp_path/'analysis').exists()
