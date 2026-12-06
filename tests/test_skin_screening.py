"""Sampling/recording checks; these fixtures do not validate a human pulse."""
import hashlib
import json

import numpy as np
import pytest

from pulsetrace.face_sampling import FaceSamplingComparison
from pulsetrace.recovery import skin_mean
from pulsetrace.sampling import FrameSampler
from pulsetrace.skin_screening import CONFIG,SkinGlareComparison,original_mask,pixel_selection
from test_face_sampling_comparison import fixture,audit


@pytest.mark.parametrize('offset',[0.,.4,3.])
def test_screening_outline_matches_original_integer_mask_without_changing_it(offset):
    image,points=fixture();points=points+[offset,0]
    image=np.random.default_rng(9).integers(1,255,size=image.shape,dtype=np.uint8)
    baseline,count=skin_mean(image,points);mask=original_mask(image,points)
    assert mask.sum()==count
    np.testing.assert_array_equal(image[mask].mean(axis=0)[::-1],baseline)


@pytest.mark.parametrize('rgb',[[70,50,40],[150,110,80],[210,180,150],[250,200,180]])
def test_uniform_warm_colors_survive_without_rgb_filtering(rgb):
    image,points=fixture();image[:]=rgb[::-1]
    sampler=SkinGlareComparison();result=sampler.sample(image,points,0)['methods']['skin_glare']
    assert result['status']=='available'
    np.testing.assert_array_equal(result['rgb'],rgb)
    assert result['screening']['retained_fraction']==1
    image[:]=[90,130,180]
    changed=sampler.sample(image,points,.03)['methods']['skin_glare']
    np.testing.assert_array_equal(changed['rgb'],[180,130,90])


def test_fixed_boundaries_and_disjoint_rejection_reasons():
    rgb=np.array([[250.,200.,180.],[251.,200.,180.],[10.,10.,10.],[0.,200.,255.]])
    clipped,dark,chroma,keep=pixel_selection(rgb)
    np.testing.assert_array_equal(clipped,[False,True,False,True])
    np.testing.assert_array_equal(dark,[False,False,True,False])
    np.testing.assert_array_equal(chroma,[False,False,False,False])
    np.testing.assert_array_equal(keep,[True,False,False,False])
    base=np.array([50.,30.,(35-.299*50-.587*30)/.114])
    assert not pixel_selection([base])[1][0]
    assert pixel_selection([base-[0,0,1e-6]])[1][0]
    # Cross each chroma boundary with a small, known RGB change, away from clipping/luma.
    for cb,cr in ((77,150),(127,150),(100,133),(100,173)):
        matrix=np.array([[.299,.587,.114],[-.168736,-.331264,.5],[.5,-.418688,-.081312]])
        inside=[100.,np.clip(cb,77+1e-5,127-1e-5)-128,np.clip(cr,133+1e-5,173-1e-5)-128]
        outside=[100.,cb-128,cr-128]
        if cb in (77,127):outside[1]+=(-1 if cb==77 else 1)*1e-5
        else:outside[2]+=(-1 if cr==133 else 1)*1e-5
        assert pixel_selection([np.linalg.solve(matrix,inside)])[3][0]
        assert not pixel_selection([np.linalg.solve(matrix,outside)])[3][0]


def test_mixed_pixel_removal_is_measured_and_baseline_and_inputs_are_preserved():
    image,points=fixture();mask=original_mask(image,points);indices=np.flatnonzero(mask)
    image.reshape(-1,3)[indices[:50]]=255
    image.reshape(-1,3)[indices[50:80]]=10
    image.reshape(-1,3)[indices[80:100]]=[220,180,20]
    original=image.copy();landmarks=points.copy();baseline,count=skin_mean(image,points)
    result=SkinGlareComparison().sample(image,points,0)['methods']['skin_glare'];details=result['screening']
    np.testing.assert_array_equal(result['rgb'],[150,110,80])
    assert result['pixels']==count-100
    assert details['candidate_pixels']==count
    assert (details['removed_clipped_pixels'],details['removed_dark_pixels'],details['removed_chroma_pixels'])==(50,30,20)
    np.testing.assert_array_equal(image,original);np.testing.assert_array_equal(points,landmarks)
    np.testing.assert_array_equal(skin_mean(image,points)[0],baseline)


@pytest.mark.parametrize('remaining',[0,29,30])
def test_insufficient_pixels_are_missing_without_baseline_fallback(remaining):
    image,points=fixture();indices=np.flatnonzero(original_mask(image,points));image[:]=[220,180,20]
    image.reshape(-1,3)[indices[:remaining]]=[80,110,150]
    result=SkinGlareComparison().sample(image,points,0)['methods']['skin_glare']
    assert result['screening']['retained_pixels']==remaining
    if remaining<30:
        assert result['reason']=='insufficient_screened_pixels' and result['pixels']==0
        assert result['rgb']==[None,None,None]
    else:assert result['status']=='available' and result['pixels']==30


@pytest.mark.parametrize('reset',['face_loss','gap','format','invalid_rgb','invalid_geometry'])
def test_membership_changes_are_observed_and_history_does_not_cross_interruptions(reset):
    image,points=fixture();sampler=SkinGlareComparison()
    first=sampler.sample(image,points,0)['methods']['skin_glare']['screening']
    assert first['classification_flip_fraction'] is None and first['flip_common_pixels']==0
    mask=original_mask(image,points);indices=np.flatnonzero(mask);removed=len(indices)//2
    image.reshape(-1,3)[indices[:removed]]=255
    second=sampler.sample(image,points,.03)['methods']['skin_glare']['screening']
    assert second['classification_flip_fraction']==removed/len(indices)
    assert second['flip_common_pixels']==len(indices)
    end=.09
    if reset=='face_loss':sampler.sample(image,None,.06)
    elif reset=='gap':end=.4
    elif reset=='format':image=np.full((161,200,3),[80,110,150],np.uint8)
    elif reset=='invalid_geometry':sampler.sample(image,points*np.nan,.06)
    else:
        invalid=image.astype(float);invalid[mask]=np.nan;sampler.sample(invalid,points,.06)
    new=sampler.sample(image,points,end)['methods']['skin_glare']['screening']
    assert new['classification_flip_fraction'] is None and new['flip_common_pixels']==0


def test_screening_has_no_geometry_smoothing_and_is_not_computed_without_the_option(monkeypatch):
    import pulsetrace.face_sampling as geometry
    import pulsetrace.skin_screening as screening
    image,points=fixture()
    monkeypatch.setattr(geometry,'fractional_skin',lambda *a,**k:pytest.fail('Unselected geometry profile was computed'))
    sampler=FrameSampler(patches=False,face_skin_diagnostic=True,face_sampling_comparison='skin-glare')
    sample=sampler.sample(image,points,0)
    assert set(sample.face_sampling_comparison['methods'])=={'skin_glare'}
    assert sampler.face_comparison.filtered is None
    monkeypatch.setattr(screening,'pixel_selection',lambda *a,**k:pytest.fail('Optional screening was computed'))
    assert FrameSampler(patches=False,face_skin_diagnostic=True).sample(image,points,0).face_sampling_comparison is None


@pytest.mark.parametrize('args',[
    ['--method','green'],['--agreement-policy','off'],['--stability-policy','flag'],
    ['--primary-source','patches'],['--face-sampling-comparison','unknown']])
def test_invalid_screening_capture_options_fail_before_camera_or_model(args,monkeypatch):
    from pulsetrace.cli import main
    import pulsetrace.tracking
    monkeypatch.setattr(pulsetrace.tracking,'FaceTracker',lambda *a,**k:pytest.fail('Camera/model must not load'))
    with pytest.raises(SystemExit):main(['webcam','--model','missing.task','--face-sampling-comparison','skin-glare',*args])


def make_capture(folder):
    from pulsetrace.live import configuration
    from pulsetrace.sample_archive import SampleWriter
    from pulsetrace.streaming import PulseStream
    image,points=fixture();sampler=FrameSampler(patches=False,face_skin_diagnostic=True,face_sampling_comparison='skin-glare')
    engine=PulseStream(primary_source='face-skin',agreement_policy='flag',step_seconds=2,comparison_diagnostics=False)
    source=folder/'samples.jsonl';rows=[dict(type='face_sampling_session',configuration=CONFIG)];windows=[]
    metadata=dict(configuration=configuration(engine),face_skin_diagnostic=dict(method='pos',mask_version=1,use='primary'),
        face_sampling_comparison=dict(configuration=CONFIG),synthetic=True,patch_measurements=False)
    with SampleWriter(source,metadata) as writer:
        for time in np.arange(0,20,1/15):
            frame=np.broadcast_to(np.array([80.,110.,150.])+np.sin(2*np.pi*1.4*time)*np.array([.2,1.8,.4]),image.shape).copy()
            sample=sampler.sample(frame,points,float(time));writer.write(sample)
            windows.extend(engine.push(sample));rows.append(sample.face_sampling_comparison)
    source.with_name('face-sampling.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    source.with_name('stream.jsonl').write_text(''.join(json.dumps(r.to_dict())+'\n' for r in windows))
    summary=dict(finalized_windows=len(windows),face_sampling_comparison=dict(configuration=CONFIG,
        samples_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),log_sha256=hashlib.sha256(source.with_name('face-sampling.jsonl').read_bytes()).hexdigest()))
    source.with_name('stream-summary.json').write_text(json.dumps(summary))
    return source


def change_sidecar(source,change):
    sidecar=source.with_name('face-sampling.jsonl');rows=[json.loads(line) for line in sidecar.read_text().splitlines()]
    change(rows);sidecar.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    path=source.with_name('stream-summary.json');summary=json.loads(path.read_text())
    summary['face_sampling_comparison']['log_sha256']=hashlib.sha256(sidecar.read_bytes()).hexdigest()
    path.write_text(json.dumps(summary))


def test_audit_rejects_inconsistent_pixel_counts_before_analysis(audit,tmp_path):
    source=make_capture(tmp_path/'capture')
    change_sidecar(source,lambda rows:rows[1]['methods']['skin_glare']['screening'].update(retained_pixels=999999))
    with pytest.raises(ValueError,match='partition'):audit.run(source,tmp_path/'analysis')
    assert not (tmp_path/'analysis').exists()


def test_audit_withholds_complete_original_support_if_screened_sample_is_missing(audit,tmp_path):
    source=make_capture(tmp_path/'capture')
    def remove(rows):
        for row in rows[1:]:
            if 12<row['time_s']<12.1:
                item=row['methods']['skin_glare'];d=item['screening']
                item.update(status='unavailable',reason='insufficient_screened_pixels',rgb=[None,None,None],pixels=0)
                d.update(retained_pixels=0,retained_fraction=0.,removed_chroma_pixels=d['candidate_pixels'])
    change_sidecar(source,remove);report=audit.run(source,tmp_path/'analysis')
    assert report['baseline_reproduced'] and report['batch_parity']['passed']
    assert report['counts']['baseline']=={'estimate':4}
    assert report['counts']['skin_glare']=={'estimate':1,'unavailable':3}
    for row in report['windows'][1:]:
        assert row['outcomes']['skin_glare']['methods']['pos']['reason']=='missing_face_skin_samples'
