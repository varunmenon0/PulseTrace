from dataclasses import replace
import json

import numpy as np
import pytest

from pulsetrace.face_skin import sample_face_skin
from pulsetrace.sampling import FrameSampler
from pulsetrace.sample_archive import SampleReader,SampleWriter
from pulsetrace.streaming import PulseStream
from pulsetrace.live import configuration,replay_samples,verify_batch,preview_frame
from test_streaming import samples


CONFIG=dict(method='pos',mask_version=1,use='diagnostic_only')


def paired_samples():
    for sample in samples(seconds=20):
        rgb=np.array([140.,110.,90.])+np.sin(2*np.pi*1.5*sample.time)*np.array([.6,3.,.2])
        yield replace(sample,face_skin=dict(status='available',reason=None,rgb=rgb,pixels=1000))


def test_sampling_addition_preserves_every_original_measurement():
    from pulsetrace.controlled import ControlledTracker
    image=np.full((240,320,3),100,np.uint8)
    points=ControlledTracker().detect(image,0.)
    a,b=FrameSampler(),FrameSampler(face_skin_diagnostic=True)
    for t in (0.,.1,.2):
        original,new=a.sample(image,points,t),b.sample(image,points,t)
        for field in ('rgb','pixels','geometry','patch_rgb','patch_pixels'):
            for name in getattr(original,field):np.testing.assert_array_equal(getattr(original,field)[name],getattr(new,field)[name])
        assert new.face_skin is not None
    assert b.sample(image,None,.3).face_skin['reason']=='face_not_tracked'
    assert sample_face_skin(image,np.zeros((10,2)))['reason']=='invalid_face_geometry'


def test_same_window_diagnostic_never_replaces_main_estimate_or_holds_stale_value(tmp_path,monkeypatch):
    data=list(paired_samples());base=PulseStream();extra=PulseStream()
    original=[r for s in data for r in base.push(replace(s,face_skin=None))]
    actual=[r for s in data for r in extra.push(s)]
    assert len(actual)==len(original)==2
    for x,y in zip(actual,original):
        assert x.bpm==y.bpm and x.status==y.status and x.support==y.support
        dx,dy=x.to_dict(),y.to_dict();skin=dx['quality'].pop('face_skin_pos')
        assert dx==dy and skin['bpm']==pytest.approx(90,abs=1)
        assert skin['analysis_start_s']==x.analysis_start_s
        assert skin['analysis_end_s']<=x.analysis_end_s
    assert verify_batch({0:data},actual,extra)['passed']
    state=extra.state(data[-1].time+1)
    assert state['status']=='capture_stalled' and state['bpm'] is None
    # Preview must render unavailable on a stalled capture, even with a prior diagnostic.
    import pulsetrace.demo_layout as layout
    messages=[]
    with monkeypatch.context() as patch:
        patch.setattr(layout,'text',lambda draw,message,*args,**kwargs:messages.append(message))
        assert preview_frame(np.zeros((240,320,3),np.uint8),None,state,data[-1].time+1).shape==(700,1120,3)
    assert 'Camera paused · reading cleared' in messages
    assert not any(m.endswith('%') for m in messages)
    assert f"{state['latest_window']['quality']['face_skin_pos']['bpm']:.1f} BPM" not in messages
    metadata=dict(configuration=configuration(extra),face_skin_diagnostic=CONFIG)
    path=tmp_path/'samples.jsonl'
    with SampleWriter(path,metadata) as writer:
        for s in data:writer.write(s)
    with SampleReader(path) as reader:
        assert reader.header['schema_version']==3
        restored=list(reader)
    np.testing.assert_array_equal(restored[0].face_skin['rgb'],data[0].face_skin['rgb'])
    result=replay_samples(path,tmp_path/'replay',verify=True)
    assert result['batch_parity']['passed']
    assert result['face_skin_diagnostic']==dict(finalized_windows=2,candidate_windows=2,applied_to_primary=False)
    events=[json.loads(l) for l in (tmp_path/'replay/stream.jsonl').read_text().splitlines()]
    assert [e for e in events if e['type']=='window']==json.loads(json.dumps([r.to_dict() for r in actual]))


def test_missing_skin_samples_withhold_diagnostic_without_changing_original_gate():
    engine=PulseStream();results=[]
    for sample in paired_samples():
        if 5<sample.time<5.1:
            sample=replace(sample,face_skin=dict(status='unavailable',reason='invalid_rgb',rgb=np.full(3,np.nan),pixels=0))
        results.extend(engine.push(sample))
    diagnostic=results[0].to_dict()['quality']['face_skin_pos']
    assert diagnostic['bpm'] is None and diagnostic['reason']=='missing_face_skin_samples'
    assert results[0].bpm is not None


@pytest.mark.parametrize('background',[False,True])
def test_schema_three_validates_presence_and_can_coexist_with_background(tmp_path,background):
    sample=next(paired_samples());meta=dict(face_skin_diagnostic=CONFIG)
    if background:
        meta['background_reference']=dict(roi=[0,0,.1,.1])
        sample=replace(sample,background=dict(status='available',reason=None,rgb=np.array([100.,110.,120.]),pixels=100,bounds=[0,0,10,10]))
    path=tmp_path/'samples.jsonl'
    with SampleWriter(path,meta) as writer:writer.write(sample)
    with SampleReader(path) as reader:assert next(iter(reader)).face_skin['status']=='available'
    rows=[json.loads(l) for l in path.read_text().splitlines()];rows[1].pop('face_skin')
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with SampleReader(path) as reader:
        with pytest.raises(ValueError,match='Face-skin fields'):list(reader)
