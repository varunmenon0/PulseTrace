import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from pulsetrace.controlled import ControlledTracker
from pulsetrace.face_sampling import CONFIG,METHODS,FaceSamplingComparison,fractional_skin
from pulsetrace.sampling import FrameSampler


def fixture():
    image=np.full((160,200,3),[80,110,150],np.uint8)
    points=ControlledTracker().detect(image,0)
    points[(points==0).all(axis=1)]=[100,80]
    return image,points


@pytest.mark.parametrize('profile',[True,'skin-glare'])
def test_comparison_preserves_every_baseline_measurement_and_inputs(profile):
    image,points=fixture();original=points.copy()
    a=FrameSampler(face_skin_diagnostic=True,patches=False)
    b=FrameSampler(face_skin_diagnostic=True,patches=False,face_sampling_comparison=profile)
    for t in (0,.03,.06):
        left,right=a.sample(image,points,t),b.sample(image,points,t)
        for field in ('rgb','pixels','geometry','patch_rgb','patch_pixels'):
            for name,value in getattr(left,field).items():np.testing.assert_array_equal(value,getattr(right,field)[name])
        np.testing.assert_array_equal(left.face_skin['rgb'],right.face_skin['rgb'])
        assert left.face_skin['pixels']==right.face_skin['pixels']
        assert right.face_sampling_comparison['time_s']==t
        for method in right.face_sampling_comparison['methods'].values():
            np.testing.assert_allclose(method['rgb'],[150,110,80],atol=1e-10)
            assert method['pixels']>=30
    np.testing.assert_array_equal(points,original)


@pytest.mark.parametrize('problem',['face_loss','gap','format','invalid'])
def test_stabilizer_resets_without_using_stale_geometry(problem):
    image,points=fixture();sampler=FaceSamplingComparison()
    sampler.sample(image,points,0);moved=points+[2,0];sampler.sample(image,moved,.03)
    assert not np.array_equal(sampler.filtered,moved/[200,160])
    if problem in ('face_loss','invalid'):
        invalid=None if problem=='face_loss' else points*np.nan
        result=sampler.sample(image,invalid,.06)
        assert all(m['status']=='unavailable' for m in result['methods'].values());end=.09
    elif problem=='format':image=np.full((161,200,3),100,np.uint8);end=.06
    else:end=.4
    sampler.sample(image,moved,end)
    np.testing.assert_array_equal(sampler.filtered,moved/[image.shape[1],image.shape[0]])


def test_geometry_smoothing_reduces_jitter_without_freezing_motion():
    image,points=fixture();sampler=FaceSamplingComparison();raw=[];filtered=[]
    for i in range(90):
        moved=points+[(-1)**i*.4,0];sampler.sample(image,moved,i/30)
        raw.append(moved[0,0]);filtered.append(sampler.filtered[0,0]*200)
    assert np.std(filtered[30:])<np.std(raw[30:])*.5
    for i in range(90,120):sampler.sample(image,points+[8,0],i/30)
    assert abs(sampler.filtered[0,0]*200-(points[0,0]+8))<.3


def test_fractional_motion_changes_sampling_and_color_is_never_temporally_filtered():
    image,points=fixture();image[:]=np.arange(200,dtype=np.uint8)[None,:,None]+20
    a=fractional_skin(image,points);b=fractional_skin(image,points+[.4,0])
    assert 0<b['rgb'][0]-a['rgb'][0]<1
    sampler=FaceSamplingComparison();sampler.sample(image,points,0)
    now=sampler.sample(np.full_like(image,200),points,.03)
    for result in now['methods'].values():np.testing.assert_allclose(result['rgb'],200,atol=1e-10)


@pytest.fixture
def audit():
    folder=Path(__file__).parents[1]/'scripts';sys.path.insert(0,str(folder))
    try:
        spec=importlib.util.spec_from_file_location('paired_face_audit',folder/'audit_face_sampling.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    finally:sys.path.remove(str(folder))
    return module


def make_capture(folder,*,motion=True,missing_variant=None):
    from test_face_skin_live import paired_samples,CONFIG as FACE_CONFIG
    from pulsetrace.streaming import PulseStream
    from pulsetrace.live import configuration
    from pulsetrace.sample_archive import SampleWriter
    engine=PulseStream(primary_source='face-skin',agreement_policy='flag',step_seconds=2)
    source=folder/'samples.jsonl';sidecar=folder/'face-sampling.jsonl';readings=[]
    rows=[dict(type='face_sampling_session',configuration=CONFIG)]
    with SampleWriter(source,dict(configuration=configuration(engine),face_skin_diagnostic=FACE_CONFIG,
        face_sampling_comparison=dict(configuration=CONFIG),synthetic=True)) as writer:
        for sample in paired_samples():
            if motion and 10<sample.time<10.1:
                for region in ('forehead','left_cheek','right_cheek'):sample.geometry[region][2]=.1
            writer.write(sample);readings.extend(engine.push(sample))
            methods={name:dict(status='available',reason=None,rgb=sample.face_skin['rgb'].tolist(),pixels=1000.) for name in METHODS}
            if missing_variant is not None and 12<sample.time<12.1:
                methods[missing_variant]=dict(status='unavailable',reason='invalid_face_geometry',rgb=[None,None,None],pixels=0.)
            rows.append(dict(type='face_sampling_comparison',time_s=sample.time,methods=methods))
    sidecar.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    source.with_name('stream.jsonl').write_text(''.join(json.dumps(r.to_dict())+'\n' for r in readings))
    summary=dict(finalized_windows=len(readings),face_sampling_comparison=dict(configuration=CONFIG,
        samples_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),log_sha256=hashlib.sha256(sidecar.read_bytes()).hexdigest()))
    source.with_name('stream-summary.json').write_text(json.dumps(summary))
    return source


def test_audit_preserves_identical_support_rejections_and_baseline(audit,tmp_path):
    source=make_capture(tmp_path/'capture');result=audit.run(source,tmp_path/'analysis')
    assert result['baseline_reproduced'] and result['batch_parity']['passed']
    assert result['counts']['baseline']==result['counts']['fractional']==result['counts']['stabilized_fractional']
    assert len(result['windows'])==4
    assert any(r['outcomes']['baseline']['status']=='unavailable' for r in result['windows'])
    for row in result['windows']:
        assert row['outcomes']['baseline']==row['outcomes']['fractional']==row['outcomes']['stabilized_fractional']


def test_corrupted_sidecar_stops_before_analysis(audit,tmp_path):
    source=make_capture(tmp_path/'capture');sidecar=source.with_name('face-sampling.jsonl')
    sidecar.write_text(sidecar.read_text()+'{}\n')
    with pytest.raises(ValueError,match='checksums'):audit.run(source,tmp_path/'analysis')
    assert not (tmp_path/'analysis').exists()


def test_missing_variant_support_is_not_repaired_or_replaced_with_baseline(audit,tmp_path):
    source=make_capture(tmp_path/'capture',motion=False,missing_variant='stabilized_fractional')
    result=audit.run(source,tmp_path/'analysis')
    assert result['counts']['baseline']=={'estimate':4}
    assert result['counts']['fractional']=={'estimate':4}
    assert result['counts']['stabilized_fractional']=={'estimate':1,'unavailable':3}


def test_invalid_comparison_cli_source_fails_before_tracker(monkeypatch):
    from pulsetrace.cli import main
    import pulsetrace.tracking
    monkeypatch.setattr(pulsetrace.tracking,'FaceTracker',lambda *a,**k:pytest.fail('Must validate first'))
    with pytest.raises(SystemExit):main(['webcam','--model','missing.task','--primary-source','patches','--face-sampling-comparison'])


@pytest.mark.parametrize('profile',['geometry','skin-glare'])
def test_webcam_flag_writes_paired_consumed_samples_and_audits_them(audit,tmp_path,monkeypatch,capsys,profile):
    import queue,threading
    import pulsetrace.capture as capture
    import pulsetrace.tracking as tracking
    import pulsetrace.live as live
    from pulsetrace.cli import main
    image,points=fixture()
    class Tracker:
        def __init__(self,*a):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
    class Camera:
        def __init__(self,tracker,sampler,**kw):
            assert sampler.face_comparison is not None and not sampler.patches
            self.queue=queue.Queue();times=np.arange(0,20,1/30)
            for t in times:
                frame=np.broadcast_to(np.array([100.,110.,140.])+np.sin(2*np.pi*1.4*t)*np.array([.2,1.8,.4]),image.shape).copy()
                self.queue.put(sampler.sample(frame,points,float(t)))
            self.frames=len(times);self.dropped_samples=0;self.error=None
            self.started=live.time.monotonic()-times[-1];self.done=threading.Event();self.done.set()
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def statistics(self):return dict(backend='mock')
    monkeypatch.setattr(capture,'CameraSession',Camera);monkeypatch.setattr(tracking,'FaceTracker',Tracker)
    folder=tmp_path/'capture'
    option=[] if profile=='geometry' else [profile]
    assert main(['webcam','--model','fixture.task','--no-preview','--face-sampling-comparison',*option,'--output',str(folder)])==0
    summary=json.loads((folder/'stream-summary.json').read_text())
    lines=(folder/'face-sampling.jsonl').read_text().splitlines()
    assert len(lines)-1==summary['saved_samples']
    result=audit.run(folder/'samples.jsonl',tmp_path/'analysis')
    assert result['baseline_reproduced'] and result['batch_parity']['passed']
    assert all(counts==result['counts']['baseline'] for counts in result['counts'].values())
    if profile=='skin-glare':
        assert result['screening_statistics']['available_samples']==summary['saved_samples']
        assert result['screening_statistics']['retained_fraction']['median']==1
    capsys.readouterr()
