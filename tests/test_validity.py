import sys
from pathlib import Path

import numpy as np
import pytest

from pulsetrace.contact_reference import automatic_reference,clean_contact,contact_segments,elgendi_peaks
from pulsetrace.lighting import build_reference
from pulsetrace.recovery import score_waveform
from pulsetrace.signal import pulse_source
from pulsetrace.validity import guarded_estimate,image_observation,withhold

sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from evaluate_validity import summarize
from benchmark_validity_controls import conditions,fixture


def image_fixture(bpm=90):
    t=np.arange(360)/30
    base=np.random.default_rng(20).integers(40,180,(72,72,3)).astype(float)
    yy,xx=np.mgrid[:72,:72];mask=((xx-36)/20)**2+((yy-36)/24)**2<=1
    pulse=np.sin(2*np.pi*bpm/60*t)
    frames=np.rint(base[None]+pulse[:,None,None,None]*mask[None,:,:,None]*np.array([.6,3.,.2])).astype(np.uint8)
    rgb=frames[:,mask].mean(axis=1)
    return t,frames,rgb,np.tile([100.,110.,120.],(len(t),1))


@pytest.mark.parametrize('bpm',[48,90,120,180])
def test_contact_only_beats_recover_known_rate_and_require_edge_bracketing(bpm):
    t=np.arange(900)/30
    x=np.sin(2*np.pi*bpm/60*t)+.1*np.sin(2*np.pi*2*bpm/60*t)+.002*t
    segments=contact_segments(t,x)
    result=automatic_reference(segments,4.,16.)
    assert result['bpm']==pytest.approx(bpm,abs=1.)
    assert result['spectral_bpm']==pytest.approx(bpm,abs=1.)
    assert automatic_reference(segments,0.,12.)['bpm'] is None
    assert automatic_reference(segments,18.,30.)['bpm'] is None


def test_reference_never_bridges_a_gap_or_invents_beats_on_flat_input():
    t=np.r_[np.arange(0,12,1/30),np.arange(14,30,1/30)]
    segments=contact_segments(t,np.sin(2*np.pi*1.5*t))
    assert automatic_reference(segments,6,18)['bpm'] is None
    assert automatic_reference(segments,16,28)['bpm']==pytest.approx(90,abs=1)
    assert not len(elgendi_peaks(np.zeros(600)))
    flat=contact_segments(np.arange(900)/30,np.zeros(900))
    assert automatic_reference(flat,4,16)['bpm'] is None
    with pytest.raises(ValueError):contact_segments(t[::-1],np.ones(len(t)))


def test_raw_image_guard_distinguishes_global_transform_from_local_pulse():
    t,frames,_,_=image_fixture()
    assert image_observation(frames)['status']=='image_variation_not_explained'
    base=frames[0].astype(float)
    gain=1+.06*np.sin(2*np.pi*1.25*t[:,None])*np.array([1.,.5,1.5])
    global_frames=np.rint(base[None]*gain[:,None,None,:]).astype(np.uint8)
    assert image_observation(global_frames)['status']=='global_color_ambiguity'
    assert image_observation(np.tile(frames[:1],(len(t),1,1,1)))['status']=='static_input'
    assert image_observation(frames.astype(np.float32))['status']=='image_input_unavailable'


def test_static_or_missing_reference_blocks_model_before_inference():
    class MustNotRun:
        def predict_window(self,frames):raise AssertionError('Inference must be blocked')
    t,frames,rgb,bg=image_fixture()
    static=np.tile(frames[:1],(len(t),1,1,1))
    result=guarded_estimate(t,static,rgb,bg,quality_eligible=True,source='efficientphys',backend=MustNotRun())
    assert result['bpm'] is None and result['status']=='static_input' and not result['inference_performed']
    result=guarded_estimate(t,frames,rgb,None,quality_eligible=True,source='efficientphys',backend=MustNotRun())
    assert result['bpm'] is None and result['status']=='reference_unavailable' and not result['inference_performed']
    assert guarded_estimate(t,frames,rgb,bg,quality_eligible=False)['status']=='original_quality_exclusions'
    assert guarded_estimate([],None,None,None,quality_eligible=False)['status']=='original_quality_exclusions'


def test_guard_only_withholds_and_preserves_the_original_candidate_frequency():
    t,frames,rgb,bg=image_fixture()
    raw=score_waveform(t,pulse_source(rgb,30.,'pos')).bpm
    result=guarded_estimate(t,frames,rgb,bg,quality_eligible=True)
    assert raw is not None and result['bpm']==raw and result['raw_bpm']==raw
    light=np.tile([100.,110.,120.],(len(t),1))*(1+.05*np.sin(2*np.pi*(raw/60)*t[:,None]))
    decision=withhold(raw,image_observation(frames),build_reference(t,light))
    assert decision['bpm'] is None and decision['raw_bpm']==raw and decision['status']=='lighting_overlap'


def test_same_inputs_cannot_distinguish_localized_lighting_from_a_pulse():
    t,frames,rgb,bg=image_fixture()
    pulse=guarded_estimate(t,frames,rgb,bg,quality_eligible=True)
    light=guarded_estimate(t,frames.copy(),rgb.copy(),bg.copy(),quality_eligible=True)
    assert pulse==light and pulse['bpm'] is not None
    # A passing screen is not pulse validation. This counterexample remains
    # explicit rather than hidden by a special fixture label or expected BPM.


def test_reference_denominator_keeps_camera_abstentions():
    rows=[dict(nominal_contact=dict(bpm=90),estimates={'source':{'raw':dict(bpm=91,contact_error_bpm=1),
                                                            'combined':dict(bpm=None,contact_error_bpm=None)}}),
          dict(nominal_contact=dict(bpm=90),estimates={'source':{'raw':dict(bpm=None,contact_error_bpm=None),
                                                            'combined':dict(bpm=None,contact_error_bpm=None)}})]
    raw=summarize(rows,'source','raw');screened=summarize(rows,'source','combined')
    assert raw['reference_valid_windows']==screened['reference_valid_windows']==2
    assert raw['coverage']==.5 and screened['coverage']==0


def test_control_matrix_keeps_all_predeclared_cases_and_shared_quantized_inputs():
    import json
    root=Path(__file__).parents[1]/'examples/extraction-experiments'
    protocol=json.loads((root/'validity-protocol.json').read_text())
    spec=json.loads((root/'validity-fixtures.json').read_text())
    cases=list(conditions(protocol))
    assert len(cases)==115 and {c['case'] for c in cases}==set(protocol['synthetic_controls']['cases'])
    base=np.random.default_rng(1).integers(40,180,(72,72,3),dtype=np.uint8)
    condition=next(c for c in cases if c['case']=='pulse_only')
    first=fixture(base,condition,spec,protocol['synthetic_controls'])
    second=fixture(base,condition,spec,protocol['synthetic_controls'])
    for a,b in zip(first,second):np.testing.assert_array_equal(a,b)
    t,frames,rgb,bg=first
    yy,xx=np.mgrid[:72,:72];mask=((xx-36)/20)**2+((yy-36)/24)**2<=1
    np.testing.assert_array_equal(rgb,frames[:,mask].mean(axis=1))
    assert frames.dtype==np.uint8 and bg.shape==rgb.shape
