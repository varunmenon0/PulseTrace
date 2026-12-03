from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from pulsetrace.face_skin import signal_quality
from pulsetrace.live import configuration, preview_frame, quality_color, replay_samples, verify_batch
from pulsetrace.sample_archive import SampleWriter
from pulsetrace.sampling import FrameSampler
from pulsetrace.streaming import PulseStream
from test_face_skin_live import paired_samples, CONFIG


@pytest.mark.parametrize('policy', ['full', 'continuous'])
@pytest.mark.parametrize('interruption', [False, True])
def test_lean_path_preserves_full_comparison_estimates_support_and_quality(policy, interruption):
    data = list(paired_samples())
    if interruption:
        for s in data:
            if 12.05 < s.time < 12.1:
                for n in ('left_cheek', 'right_cheek'): s.geometry[n][2] = .1
    old = PulseStream(primary_source='face-skin', agreement_policy='flag', window_policy=policy, comparison_diagnostics=True)
    lean = PulseStream(primary_source='face-skin', agreement_policy='flag', window_policy=policy)
    baseline = [r.to_dict() for s in data for r in old.push(s)]
    actual_readings = [r for s in data for r in lean.push(s)]
    for expected, reading in zip(baseline, actual_readings):
        expected['quality'].pop('patch_comparison')
        expected['quality'].pop('pulse_methods')
        assert reading.to_dict() == expected
    assert len(actual_readings) == len(baseline) == 2
    assert verify_batch({0:data}, actual_readings, lean)['passed']


@pytest.mark.parametrize('agreement,expected_calls', [('off',1), ('flag',2)])
def test_lean_window_never_calls_patch_pipeline_and_analyzes_only_larger_face(monkeypatch, agreement, expected_calls):
    import pulsetrace.streaming as streaming
    import pulsetrace.face_skin as skin
    original=skin.analyze; calls=[]
    def analyze(*args, **kwargs):
        calls.append(kwargs.get('method')); return original(*args, **kwargs)
    monkeypatch.setattr(skin,'analyze',analyze)
    monkeypatch.setattr(streaming,'build_regional_comparison',lambda *a,**k:pytest.fail('Patch comparison ran in lean mode'))
    engine=PulseStream(primary_source='face-skin',agreement_policy=agreement)
    for s in paired_samples():
        if engine.push(s):break
    assert len(calls)==expected_calls and calls[0]=='pos'
    assert engine.latest.bpm==pytest.approx(90,abs=1)


def test_parent_only_sampling_preserves_all_used_measurements_and_skips_partition_work(monkeypatch):
    from pulsetrace.controlled import ControlledTracker
    import pulsetrace.subpixel as subpixel
    image=np.tile(np.arange(320,dtype=np.uint16)%160+60,(240,1)).astype(np.uint8)
    image=np.stack([image,np.flip(image,axis=1),image//2+50],axis=-1)
    points=ControlledTracker().detect(image,0.)
    full=FrameSampler(face_skin_diagnostic=True)
    expected=[full.sample(image,points,t) for t in (0.,.1,.2)]
    monkeypatch.setattr(subpixel,'_equal_area_cuts',lambda *a:pytest.fail('Unused patch partition computed'))
    lean=FrameSampler(face_skin_diagnostic=True,patches=False)
    for t, baseline in zip((0.,.1,.2),expected):
        actual=lean.sample(image,points,t)
        for field in ('rgb','pixels','geometry'):
            for n in getattr(actual,field):
                np.testing.assert_array_equal(getattr(actual,field)[n],getattr(baseline,field)[n])
        np.testing.assert_array_equal(actual.face_skin['rgb'],baseline.face_skin['rgb'])
        assert actual.face_skin['pixels']==baseline.face_skin['pixels']
        assert all(np.isnan(v).all() for v in actual.patch_rgb.values())
        assert all(v==0 for v in actual.patch_pixels.values())


def test_old_archive_restores_comparison_but_can_select_identical_lean_result(tmp_path):
    old=PulseStream(primary_source='face-skin',agreement_policy='flag',comparison_diagnostics=True)
    config=configuration(old); config.pop('comparison_diagnostics')
    path=tmp_path/'samples.jsonl'
    with SampleWriter(path,dict(configuration=config,face_skin_diagnostic=CONFIG)) as writer:
        for s in paired_samples():writer.write(s)
    replay_samples(path,tmp_path/'legacy',verify=True)
    replay_samples(path,tmp_path/'lean',comparison_diagnostics=False,verify=True)
    def windows(folder):
        return [r for l in (folder/'stream.jsonl').read_text().splitlines() if (r:=json.loads(l))['type']=='window']
    legacy=windows(tmp_path/'legacy'); lean=windows(tmp_path/'lean')
    assert 'pulse_methods' in legacy[0]['quality'] and 'pulse_methods' not in lean[0]['quality']
    for r in legacy:
        r['quality'].pop('pulse_methods'); r['quality'].pop('patch_comparison')
    assert lean==legacy


def test_archive_with_no_patch_measurements_rejects_patch_override(tmp_path):
    engine=PulseStream(primary_source='face-skin')
    path=tmp_path/'samples.jsonl'
    with SampleWriter(path,dict(configuration=configuration(engine),face_skin_diagnostic=CONFIG,patch_measurements=False)) as writer:
        for sample in paired_samples():
            writer.write(replace(sample,patch_rgb={n:np.full(3,np.nan) for n in sample.patch_rgb},
                patch_pixels={n:0 for n in sample.patch_pixels}))
    result=replay_samples(path,tmp_path/'lean',verify=True)
    assert result['estimated_windows']==2
    for options in (dict(primary_source='patches'), dict(comparison_diagnostics=True)):
        with pytest.raises(ValueError,match='no patch measurements'):
            replay_samples(path,tmp_path/'reject',**options)
    assert not (tmp_path/'reject').exists()


@pytest.mark.parametrize('status', ['waiting_for_face','capture_stalled','measuring','uncertain','stabilizing'])
def test_quality_never_displays_stale_or_withheld_confidence(status):
    row=dict(quality=dict(face_skin_pos=dict(peak_fraction=.99,reason=None)))
    assert signal_quality(row,status)['percent'] is None


def test_quality_is_raw_spectral_fraction_and_does_not_change_estimates():
    row=dict(quality=dict(face_skin_pos=dict(peak_fraction=.437,reason=None)))
    original=deepcopy(row)
    assert signal_quality(row,'estimate')==dict(percent=44,metric='pos_peak_power_fraction',calibrated=False)
    assert row==original
    assert quality_color(20)=='#D94A45' and quality_color(60)=='#D5A52B' and quality_color(90)=='#2A9661'
    assert quality_color(45) not in (quality_color(20),quality_color(60))


def test_preview_has_exactly_one_bpm_and_no_competing_estimates(monkeypatch):
    import pulsetrace.demo_layout as layout
    engine=PulseStream(primary_source='face-skin',agreement_policy='flag')
    for s in paired_samples():engine.push(s)
    state=engine.state(); messages=[]
    monkeypatch.setattr(layout,'text',lambda draw,message,*a,**k:messages.append(message))
    frame=preview_frame(np.zeros((240,320,3),np.uint8),None,state,20.)
    assert frame.shape==(700,1120,3)
    assert messages.count('BPM')==1
    assert 'Signal quality' in messages and any(m.endswith('%') for m in messages)
    assert not any('Patch' in m or 'comparison' in m or 'Methods agree' in m for m in messages)
    assert state['signal_quality']['percent'] is not None
