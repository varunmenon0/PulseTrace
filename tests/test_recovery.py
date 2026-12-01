import json
from pathlib import Path
import sys

import numpy as np
import pytest

from pulsetrace.recovery import (PROFILES,EfficientPhysBackend,crop_face,first_face_box,
    score_waveform,skin_mean,smoothness_prior,standardize,uniform_indices)
from pulsetrace.signal import analyze,prepare_series

sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from benchmark_recovery import PRIMARY,metrics,passes,require_original_support,select
from audit_recovery_reference import contact_waveform


def test_sparse_prior_matches_reference_dense_equation():
    x=np.random.default_rng(5).normal(size=31)
    d=np.diff(np.eye(len(x)),n=2,axis=0)
    expected=(np.eye(len(x))-np.linalg.inv(np.eye(len(x))+100**2*d.T@d))@x
    np.testing.assert_allclose(smoothness_prior(x),expected,atol=1e-10)
    np.testing.assert_allclose(smoothness_prior(np.arange(31.)),0,atol=1e-9)
    with pytest.raises(ValueError):smoothness_prior(np.ones(2))


def test_baseline_waveform_hook_preserves_original_scoring_exactly():
    t=2+np.arange(360)/30;wave=np.sin(2*np.pi*1.8*t)+.02*t**2
    dummy=np.ones((len(t),3));grid,*_=prepare_series(t,dummy)
    expected=analyze(t,dummy,_source=lambda rgb,fs:np.interp(grid,t,wave))
    actual=score_waveform(t,wave)
    np.testing.assert_array_equal(actual.pulse,expected.pulse)
    np.testing.assert_array_equal(actual.power,expected.power)
    assert actual.bpm==expected.bpm
    assert actual.warnings==expected.warnings


@pytest.mark.parametrize('bpm',[48,90,120,180])
@pytest.mark.parametrize('profile',PROFILES)
def test_fixed_filters_preserve_broad_synthetic_rates(bpm,profile):
    t=np.arange(360)/30
    wave=np.sin(2*np.pi*bpm/60*t)+.02*t**2
    value=score_waveform(t,wave,profile)
    assert value.bpm is not None and abs(value.bpm-bpm)<1
    derivative=np.r_[wave[0],np.diff(wave)]
    integrated=score_waveform(t,derivative,profile,derivative=True)
    np.testing.assert_allclose(integrated.pulse,value.pulse,atol=1e-10)


@pytest.mark.parametrize('profile',PROFILES)
def test_no_pulse_controls_are_not_misrepresented_as_validation(profile):
    t=np.arange(360)/30
    assert score_waveform(t,np.ones(len(t)),profile).bpm is None
    # A bandpass accepts in-band lighting. Keep this adversarial counterexample
    # explicit; spectral support alone must never promote a candidate.
    lighting=np.sin(2*np.pi*1.25*t)
    candidate=score_waveform(t,lighting,profile).bpm
    assert candidate is not None and abs(candidate-75)<1


def test_common_sampling_stays_on_support_and_rejects_long_gaps():
    t=3+np.arange(360)/29.97
    grid,indices=uniform_indices(t)
    assert len(grid)%10==0 and grid[-1]<=t[-1] and grid[0]==t[0]
    assert np.max(abs(t[indices]-grid))<1/29.97
    for invalid in (t[:200],t[::-1],np.delete(t,np.arange(20,40))):
        with pytest.raises(ValueError):uniform_indices(invalid)


def test_crop_and_standardization_match_float64_loader_contract():
    class Cascade:
        def detectMultiScale(self,rgb):return np.array([[20,20,21,21]])
    rgb=np.arange(80*90*3,dtype=np.uint8).reshape(80,90,3)
    box=first_face_box(rgb,Cascade())
    np.testing.assert_array_equal(box,[14,14,31,31])
    cropped=crop_face(rgb,box)
    assert cropped.shape==(72,72,3)
    frames=np.stack([cropped,np.zeros_like(cropped)])
    x=frames.astype(float);x-=x.mean();x/=x.std()
    np.testing.assert_array_equal(standardize(frames),x.astype(np.float32))
    np.testing.assert_array_equal(standardize(np.zeros((10,72,72,3))),0)


def test_missing_face_and_tampered_model_assets_fail_before_inference(tmp_path):
    mean,count=skin_mean(np.zeros((20,20,3),np.uint8),None)
    assert np.isnan(mean).all() and count==0
    (tmp_path/'EfficientPhys.py').write_text('raise RuntimeError("must not execute")')
    with pytest.raises(ValueError,match='checksum mismatch'):
        EfficientPhysBackend(tmp_path,dict(assets={'EfficientPhys.py':dict(sha256='0'*64)}))


def test_native_batching_preserves_full_video_normalization_before_trimming():
    backend=EfficientPhysBackend.__new__(EfficientPhysBackend)
    frames=np.arange(901*3,dtype=float).reshape(901,1,1,3)
    batches=[]
    def predict(x):
        batches.append(x.copy());return np.zeros(len(x))
    backend.predict_standardized=predict
    assert len(backend.predict_native(frames))==900
    assert [len(x) for x in batches]==[720,180]
    np.testing.assert_array_equal(np.concatenate(batches),standardize(frames)[:900])
    assert not np.array_equal(np.concatenate(batches),standardize(frames[:900]))
    batches.clear();backend.predict_window(frames[:360])
    np.testing.assert_array_equal(batches[0],standardize(frames[:360]))


def test_skin_average_excludes_eye_and_mouth_pixels():
    import cv2
    theta=np.linspace(0,2*np.pi,478,endpoint=False)
    points=np.column_stack([50+35*np.cos(theta),50+40*np.sin(theta)])
    holes=[((33,160,158,133,153,144),(35,40)),((362,385,387,263,373,380),(65,40)),
           ((61,40,37,0,267,270,291,321,314,17,84,91),(50,65))]
    image=np.full((100,100,3),(40,80,120),np.uint8)
    for indices,(x,y) in holes:
        angle=np.linspace(0,2*np.pi,len(indices),endpoint=False)
        points[list(indices)]=np.column_stack([x+5*np.cos(angle),y+3*np.sin(angle)])
        cv2.fillConvexPoly(image,np.rint(points[list(indices)]).astype(np.int32),(255,255,255))
    rgb,count=skin_mean(image,points)
    np.testing.assert_array_equal(rgb,[120,80,40]);assert count>1000


def fake_records():
    rows=[]
    for n in (20,22,23,24,25):
        windows=[dict(nominal_reference_bpm=80.,estimates={key:dict(bpm=81.,error_bpm=1.,rejection_reason=None)
                                                       for key in PRIMARY}) for _ in range(10)]
        rows.append(dict(recording='subject'+str(n),status='completed',windows=windows))
    return rows


def test_candidate_selection_cannot_drop_failed_records_or_abstentions():
    root=Path(__file__).parents[1]
    registry=json.loads((root/'examples/extraction-experiments/recovery-runtime.json').read_text())
    gates=json.loads((root/'examples/extraction-experiments/recovery-gates.json').read_text())
    rows=fake_records();assert select(rows,registry,gates) is not None
    assert select(rows[:-1],registry,gates) is None
    rows[-1]['status']='failed';assert select(rows,registry,gates) is None
    rows=fake_records()
    for key in PRIMARY:
        for w in rows[0]['windows'][:3]:w['estimates'][key].update(bpm=None,error_bpm=None,rejection_reason='excluded')
    assert metrics(rows,PRIMARY[0])['coverage']==.94
    assert select(rows,registry,gates) is None  # 70% for one record, despite 94% overall.


def test_candidate_selection_blocks_large_accepted_errors():
    root=Path(__file__).parents[1]
    registry=json.loads((root/'examples/extraction-experiments/recovery-runtime.json').read_text())
    gates=json.loads((root/'examples/extraction-experiments/recovery-gates.json').read_text())
    rows=fake_records()
    for key in PRIMARY:rows[0]['windows'][0]['estimates'][key]['error_bpm']=11.
    assert select(rows,registry,gates) is None


def test_per_recording_gate_is_coverage_while_error_gates_apply_to_all_accepted_windows():
    targets=dict(reference_valid_window_coverage_each_recording_minimum=.8,
        reference_valid_window_coverage_overall_minimum=.8,accepted_mae_bpm_maximum=5,
        accepted_absolute_error_bpm_maximum=10)
    m=dict(coverage=.9,mae_bpm=6.,max_error_bpm=9.)
    assert passes(m,targets,each=True)
    assert not passes(m,targets)


def test_original_support_gate_prevents_inference_without_two_usable_parents():
    require_original_support(dict(analysis_start_s=0.,usable_regions=dict(a=True,b=True,c=False)))
    for row in (dict(analysis_start_s=None,usable_regions=dict(a=True,b=True,c=True)),
                dict(analysis_start_s=0.,usable_regions=dict(a=True,b=False,c=False))):
        with pytest.raises(ValueError,match='quality/support exclusions'):require_original_support(row)


def test_contact_reference_audit_uses_timestamps_and_averages_duplicates(tmp_path):
    path=tmp_path/'ground_truth.txt'
    np.savetxt(path,np.array([[1,3,5,7],[80,80,80,80],[0,0,.1,.2]]))
    t,wave=contact_waveform(path)
    np.testing.assert_array_equal(t,[0,.1,.2])
    np.testing.assert_array_equal(wave,[2,5,7])
    np.savetxt(path,np.array([[1,3,5,7],[80,80,80,80],[0,.1,0,.2]]))
    with pytest.raises(ValueError):contact_waveform(path)
