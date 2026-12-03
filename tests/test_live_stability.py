from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from pulsetrace.cli import main
from pulsetrace.live import configuration, preview_frame, replay_samples, verify_batch
from pulsetrace.live_stability import PhotometricGuard, TemporalGuard, configuration as policy_configuration
from pulsetrace.sample_archive import SampleWriter
from pulsetrace.streaming import PulseStream
from test_face_skin_live import CONFIG
from test_streaming import samples


def skin_samples(seconds=61, bpm=84, color=(125, 95, 70), transform=None):
    for sample in samples(seconds):
        t = sample.time
        pulse = np.sin(2*np.pi*bpm/60*t)
        rgb = np.array(color, dtype=float)*(1+np.array([.006, .012, .003])*pulse)
        if transform is not None:
            rgb = transform(t, rgb)
        yield replace(sample, face_skin=dict(status='available', reason=None, rgb=rgb, pixels=1000))


def estimate(guard, end, bpm, eligible=True):
    return guard.evaluate(bpm, end-12, end, eligible=eligible)


@pytest.mark.parametrize('initial,changed', [(48, 126), (174, 84)])
def test_single_jump_is_withheld_but_persistent_change_can_reacquire(initial, changed):
    guard = TemporalGuard()
    assert estimate(guard, 12, initial)['withheld']
    assert estimate(guard, 18, initial)['withheld']  # Overlap cannot initialize.
    assert estimate(guard, 24, initial)['status'] == 'initialized'
    check = estimate(guard, 30, changed)
    assert check['withheld'] and check['history_median_bpm'] == initial
    assert estimate(guard, 36, initial)['status'] == 'consistent'
    assert estimate(guard, 42, changed)['withheld']
    assert estimate(guard, 48, changed)['withheld']  # Cannot use overlapping confirmations.
    assert estimate(guard, 54, changed)['status'] == 'reacquired'
    assert estimate(guard, 60, changed)['history_median_bpm'] == changed


def test_bad_first_candidate_does_not_lock_history_or_use_current_in_baseline():
    guard = TemporalGuard()
    assert estimate(guard, 12, 140)['withheld']
    assert estimate(guard, 18, 84)['withheld']
    assert estimate(guard, 24, 84)['withheld']
    assert estimate(guard, 30, 85)['status'] == 'initialized'
    check = estimate(guard, 36, 110)
    assert check['history_median_bpm'] == 84.5
    assert check['history_end_s'] == [18, 30] and check['withheld']


def test_missing_and_disagreeing_windows_break_confirmation_and_stale_history_expires():
    guard = TemporalGuard()
    estimate(guard, 12, 84); estimate(guard, 24, 84)
    assert estimate(guard, 30, 126)['withheld']
    assert estimate(guard, 36, 126, eligible=False)['status'] == 'not_evaluated'
    assert estimate(guard, 42, 126)['withheld']
    assert estimate(guard, 54, 126)['status'] == 'reacquired'
    assert estimate(guard, 60, None)['status'] == 'not_evaluated'
    check = estimate(guard, 84, 48)
    assert check['stale_history_reset'] and check['history_median_bpm'] is None
    assert check['withheld']


def test_ramp_can_reacquire_without_forcing_a_compact_new_level():
    guard = TemporalGuard()
    estimate(guard, 12, 48); estimate(guard, 24, 48)
    checks = [estimate(guard, end, bpm) for end, bpm in [(30, 70), (36, 90), (42, 110)]]
    assert [c['status'] for c in checks] == ['deviation', 'deviation', 'reacquired']
    assert checks[-1]['history_median_bpm'] == 48
    assert [r['bpm'] for r in guard.history] == [70, 110]


@pytest.mark.parametrize('base', [25., 80., 150., 230.])
def test_relative_photometry_allows_steady_pulse_across_brightness(base):
    guard = PhotometricGuard()
    for t in np.arange(0, 10, 1/30):
        guard.push(float(t), np.array([base]*3)*(1+.01*np.sin(2*np.pi*1.4*t)))
    assert guard.window(4., 9.)['stable']
    assert len(guard.bins) == 4


def test_gradual_color_ramp_is_detected_even_without_abrupt_per_frame_steps():
    guard = PhotometricGuard()
    for t in np.arange(0, 15, 1/30):
        # Five-second ramp, <0.3% consecutive steps: the old 2% step test misses it.
        gain = 1+.4*np.clip((t-5)/5, 0, 1)
        guard.push(float(t), np.array([120, 95, 70])*gain)
    assert guard.window(3., 12.)['status'] == 'unstable'
    assert guard.window(12.5, 14.9)['stable']
    assert len(guard.frames) < 410


@pytest.mark.parametrize('rgb', [None, [2, 2, 2], [254, 254, 254], [np.nan, 50, 50]])
def test_missing_and_near_rail_means_interrupt_image_initialization(rgb):
    guard = PhotometricGuard()
    for t in np.arange(0, 5, 1/30): guard.push(float(t), [100, 80, 60])
    assert guard.stable
    epoch = guard.epoch
    guard.push(5., rgb)
    assert not guard.stable and guard.epoch > epoch
    guard.push(5.1, [100, 80, 60])
    assert not guard.stable


@pytest.mark.parametrize('bpm', [48, 84, 126, 174])
def test_opt_in_preserves_every_raw_decision_and_has_explicit_initialization(bpm):
    baseline = PulseStream(primary_source='face-skin', agreement_policy='flag')
    guarded = PulseStream(primary_source='face-skin', agreement_policy='flag', stability_policy='flag')
    data = list(skin_samples(49, bpm=bpm)); off=[]; on=[]
    for sample in data:
        off.extend(baseline.push(sample)); on.extend(guarded.push(sample))
    assert len(off) == len(on) == 7
    for a, b in zip(off, on):
        assert (a.bpm, a.support, a.analysis_start_s, a.analysis_end_s) == (b.bpm, b.support, b.analysis_start_s, b.analysis_end_s)
        q = b.to_dict()['quality']; original = a.to_dict()['quality']
        assert {k:v for k,v in q.items() if k!='live_stability'} == original
        assert b.to_dict()['raw_bpm'] == a.bpm
    assert [r.to_dict()['unavailable_reason'] for r in on[:3]] == ['image_unstable', 'stability_initializing', 'stability_initializing']
    assert on[3].to_dict()['bpm'] == pytest.approx(bpm, abs=1)
    assert verify_batch({0:data}, on, guarded)['stability_causal_replay']


def test_live_image_interruption_clears_display_immediately_and_old_results_stay_immutable():
    engine = PulseStream(primary_source='face-skin', stability_policy='flag')
    data = list(skin_samples(34)); emitted=[]
    for sample in data: emitted.extend(engine.push(sample))
    assert engine.state()['bpm'] is not None
    before = deepcopy([r.to_dict() for r in emitted])
    changed = next(skin_samples(1/30))
    changed = replace(changed, time=34.)
    changed.face_skin['rgb'] *= 1.4
    engine.push(changed)
    assert engine.state()['bpm'] is None and engine.state()['status']=='stabilizing'
    assert not engine.stability.temporal.history
    assert [r.to_dict() for r in emitted] == before
    # Returning from a real face loss cannot revive prior history or display.
    missing = replace(changed, time=34.1, face_skin=None)
    engine.push(missing)
    assert engine.state()['status']=='waiting_for_face'
    engine.push(replace(data[-1], time=34.2))
    assert engine.state()['bpm'] is None


def test_archived_policy_restores_and_legacy_override_off_is_exact(tmp_path):
    engine = PulseStream(primary_source='face-skin', agreement_policy='flag', stability_policy='flag')
    data=list(skin_samples(37)); path=tmp_path/'samples.jsonl'; expected=[]
    with SampleWriter(path, dict(configuration=configuration(engine),face_skin_diagnostic=CONFIG,synthetic=True)) as writer:
        for sample in data:
            writer.write(sample); expected.extend(engine.push(sample))
    summary = replay_samples(path, tmp_path/'restored', verify=True)
    events = [json.loads(l) for l in (tmp_path/'restored/stream.jsonl').read_text().splitlines()]
    assert [r for r in events if r['type']=='window'] == json.loads(json.dumps([r.to_dict() for r in expected]))
    assert summary['batch_parity']['stability_causal_replay']
    replay_samples(path, tmp_path/'off', stability_policy='off', verify=True)
    off = [json.loads(l) for l in (tmp_path/'off/stream.jsonl').read_text().splitlines()]
    baseline = PulseStream(primary_source='face-skin', agreement_policy='flag')
    rows = [r.to_dict() for s in data for r in baseline.push(s)]
    assert [r for r in off if r['type']=='window'] == json.loads(json.dumps(rows))


def test_changed_archived_policy_settings_require_explicit_override(tmp_path):
    engine=PulseStream(primary_source='face-skin', stability_policy='flag')
    config=configuration(engine); config['stability_configuration']['floor_bpm']=9
    path=tmp_path/'samples.jsonl'
    with SampleWriter(path,dict(configuration=config,face_skin_diagnostic=CONFIG)) as writer:
        writer.write(next(skin_samples(1/30)))
    with pytest.raises(ValueError,match='stability settings'):
        replay_samples(path,tmp_path/'reject')
    assert not (tmp_path/'reject').exists()
    replay_samples(path,tmp_path/'override',stability_policy='off')


def test_cli_requires_supported_source_before_opening_a_camera(monkeypatch):
    import pulsetrace.tracking
    monkeypatch.setattr(pulsetrace.tracking,'FaceTracker',lambda *a:pytest.fail('No camera or model should open'))
    with pytest.raises(SystemExit):main(['webcam','--model','missing.task','--primary-source','patches','--stability-policy','flag'])
    with pytest.raises(ValueError,match='primary-source'):PulseStream(stability_policy='flag')
    with pytest.raises(ValueError,match='stability policy'):PulseStream(stability_policy='smooth')


def test_preview_explains_temporal_withholding(monkeypatch):
    import pulsetrace.demo_layout as layout
    messages=[]
    monkeypatch.setattr(layout,'text',lambda draw,message,*args,**kwargs:messages.append(message))
    state=dict(status='uncertain',bpm=None,primary_source='face-skin',latest_window=dict(
        unavailable_reason='temporal_deviation',quality={}))
    preview_frame(np.zeros((240,320,3),np.uint8),None,state,45.)
    assert 'Rate change needs another window' in messages
    assert 'Uncertain · methods disagree' not in messages


def test_configuration_matches_frozen_protocol():
    from pathlib import Path
    protocol=json.loads((Path(__file__).parents[1]/'examples/live-stability/protocol.json').read_text())
    expected=dict(protocol['photometry'], **protocol['temporal'], version=protocol['version'])
    assert policy_configuration()==expected
