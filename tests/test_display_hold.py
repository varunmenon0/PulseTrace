from copy import deepcopy

import numpy as np
import pytest

from pulsetrace.display_hold import HoldLastEstimate
from pulsetrace.face_skin import signal_quality
from pulsetrace.live import preview_frame


def state(start=0.,*,bpm=96.,reason=None,session=0):
    status='estimate' if reason is None else 'uncertain' if reason=='method_disagreement' else 'unavailable'
    fraction=.9 if reason is None else .25
    row=dict(session=session,start_s=start,end_s=start+12,observed_at_s=start+12.5,
        analysis_start_s=start+.01,analysis_end_s=start+11.99,
        bpm=bpm if reason is None else None,status=status,unavailable_reason=reason,
        raw_bpm=bpm,quality=dict(face_skin_pos=dict(peak_fraction=fraction,reason=reason)))
    return dict(session=session,status=status,bpm=row['bpm'],latest_window=row,
        primary_source='face-skin',next_available_at_s=start+14.5,
        signal_quality=signal_quality(row,status))


@pytest.mark.parametrize('reason',['spectral_rejection','method_disagreement'])
@pytest.mark.parametrize('bpm',[54.,96.,150.])
def test_retains_actual_previous_window_without_using_rejected_candidate_or_old_quality(reason,bpm):
    display=HoldLastEstimate();accepted=state(bpm=bpm)
    display.update(accepted,12.5)
    # Subsequent caller mutations cannot rewrite the retained source.
    accepted['latest_window']['analysis_start_s']=999
    rejected=state(2,bpm=180.,reason=reason);original=deepcopy(rejected)
    held=display.update(rejected,14.5)
    assert rejected==original and held['latest_window']==original['latest_window']
    assert held['status']=='retained' and held['bpm']==bpm
    assert held['measurement_status']==original['status'] and held['measurement_bpm'] is None
    source=held['held_estimate']['source_window']
    assert source['start_s']==0 and source['analysis_start_s']==.01 and source['bpm']==bpm
    assert held['held_estimate']['age_seconds']==2
    assert held['held_estimate']['expires_at_s']==18.5
    assert held['signal_quality']==original['signal_quality']
    assert held['signal_quality']['percent']!=90


def test_expiry_is_anchored_to_the_accepted_window_and_not_extended_by_more_gaps():
    display=HoldLastEstimate();display.update(state(),12.5)
    assert display.update(state(2,reason='spectral_rejection'),14.5)['status']=='retained'
    assert display.update(state(4,reason='method_disagreement'),18.49)['status']=='retained'
    expired=display.update(state(6,reason='spectral_rejection'),18.5)
    assert expired['status']=='unavailable' and expired['bpm'] is None
    assert display.update(state(8,reason='spectral_rejection'),20.5)['bpm'] is None


def test_no_first_reading_or_past_session_fallback_and_new_accepted_rates_replace_immediately():
    display=HoldLastEstimate()
    rejected=state(reason='method_disagreement')
    assert display.update(rejected,12.5)['bpm'] is None
    display.update(state(2,bpm=54),14.5)
    fresh=state(4,bpm=150)
    assert display.update(fresh,16.5)==fresh
    assert display.update(state(6,reason='spectral_rejection'),18.5)['bpm']==150
    new_session=state(reason='spectral_rejection',session=1)
    assert display.update(new_session,20)['bpm'] is None


@pytest.mark.parametrize('status',['waiting_for_face','capture_stalled','measuring','stabilizing','preparing'])
def test_face_loss_stall_and_reinitialization_clear_and_cannot_revive_old_windows(status):
    display=HoldLastEstimate();accepted=state();display.update(accepted,12.5)
    interrupted=dict(accepted,status=status,bpm=None)
    assert display.update(interrupted,13)['bpm'] is None
    # Even a caller repeating the old estimate cannot repopulate the cache.
    display.update(accepted,13.1)
    assert display.update(state(2,reason='spectral_rejection'),14.5)['bpm'] is None


@pytest.mark.parametrize('reason',['original_quality_exclusions','quality_exclusion','missing_face_skin_samples','analysis_unavailable'])
def test_tracking_and_analysis_failures_do_not_receive_a_retained_number(reason):
    display=HoldLastEstimate();display.update(state(),12.5)
    assert display.update(state(2,reason=reason),14.5)['bpm'] is None
    assert display.update(state(4,reason='spectral_rejection'),16.5)['bpm'] is None


def test_disabled_hold_preserves_strict_state_and_future_source_cannot_seed_a_hold():
    disabled=HoldLastEstimate(0);accepted=state()
    assert disabled.update(accepted,12.5) is accepted
    rejected=state(2,reason='spectral_rejection')
    assert disabled.update(rejected,14.5) is rejected
    display=HoldLastEstimate();display.update(accepted,12.4)
    assert display.update(rejected,14.5)['bpm'] is None


def test_preview_marks_the_previous_number_and_shows_only_the_latest_window_quality(monkeypatch):
    import pulsetrace.demo_layout as layout
    display=HoldLastEstimate();display.update(state(),12.5)
    held=display.update(state(2,reason='spectral_rejection'),14.5)
    messages=[]
    monkeypatch.setattr(layout,'text',lambda draw,message,*a,**k:messages.append(message))
    preview_frame(np.zeros((240,320,3),np.uint8),None,held,14.5)
    assert '96.0' in messages and '25%' in messages and '90%' not in messages
    assert 'Last heart-rate estimate' in messages
    assert 'Updating · showing last estimate' in messages
    assert 'Last update 2.0s ago' in messages
    assert not any(message.endswith(' analyzed') for message in messages)


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-1.,12.1,True])
def test_invalid_hold_configuration_is_rejected(value):
    with pytest.raises(ValueError):HoldLastEstimate(value)


@pytest.mark.parametrize('value',['nan','inf','-1','13'])
def test_cli_validates_hold_before_loading_the_tracker(value,monkeypatch):
    from pulsetrace.cli import main
    import pulsetrace.tracking
    monkeypatch.setattr(pulsetrace.tracking,'FaceTracker',lambda *a,**k:pytest.fail('Must validate first'))
    with pytest.raises(SystemExit):main(['webcam','--model','missing.task','--hold-seconds',value])


@pytest.mark.parametrize("confirm", [False, True])
def test_webcam_holds_only_state_events_and_preserves_rejected_window_logs(tmp_path,monkeypatch,capsys,confirm):
    import json
    import queue
    import threading
    import pulsetrace.capture as capture
    import pulsetrace.face_skin as skin
    import pulsetrace.live as live
    import pulsetrace.tracking as tracking
    from pulsetrace.cli import main
    from test_face_skin_live import paired_samples
    clock=dict(now=0.)
    monkeypatch.setattr(live.time,'monotonic',lambda:clock['now'])
    class Samples(queue.Queue):
        def get(self,*a,**k):
            sample=super().get(*a,**k);clock['now']=sample.time;return sample
    class Camera:
        def __init__(self,tracker,sampler,**kwargs):
            assert not sampler.patches
            data=list(paired_samples());self.queue=Samples()
            for s in data:self.queue.put(s)
            self.frames=len(data);self.dropped_samples=0;self.error=None;self.started=0.
            self.done=threading.Event();self.done.set()
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def statistics(self):return dict(backend='mock')
    class Tracker:
        def __init__(self,*a):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
    compare=skin.compare_window
    def missing(s,row,**kwargs):
        result=compare(s,row,**kwargs)
        if row['start_s']>=5 and kwargs.get('method','pos')=='pos':
            result.update(status='unavailable',bpm=None,reason='spectral_rejection',peak_fraction=.25)
        return result
    monkeypatch.setattr(capture,'CameraSession',Camera)
    monkeypatch.setattr(tracking,'FaceTracker',Tracker)
    monkeypatch.setattr(skin,'compare_window',missing)
    flags = ['--confirm-readings'] if confirm else []
    assert main(['webcam','--model','fixture.task','--no-preview','--output',str(tmp_path),*flags])==0
    events=[json.loads(line) for line in (tmp_path/'stream.jsonl').read_text().splitlines()]
    windows=[r for r in events if r['type']=='window']
    assert [r['status'] for r in windows]==['estimate','unavailable','unavailable']
    assert all(r['bpm'] is None for r in windows[1:])
    held=[r for r in events if r['type']=='state' and r['status']=='retained']
    if confirm:
        assert not held
        assert events[0]['display_confirmation']['consecutive_windows'] == 2
        assert any(r.get('awaiting_confirmation') for r in events if r['type'] == 'state')
    else:
        assert held and all(r['bpm']==windows[0]['bpm'] for r in held)
    assert all(r['measurement_bpm'] is None and r['signal_quality']['percent']==25 for r in held)
    summary=json.loads((tmp_path/'stream-summary.json').read_text())
    assert summary['estimated_windows']==summary['raw_estimated_windows']==1
    assert summary['finalized_windows']==3
    assert summary['final_state']['status'] == ('unavailable' if confirm else 'retained')
    assert events[0]['display_hold']['max_age_seconds']==6
    # Replay still emits the exact same gaps as the camera measurement log.
    live.replay_samples(tmp_path/'samples.jsonl',tmp_path/'replay')
    replay=[r for line in (tmp_path/'replay/stream.jsonl').read_text().splitlines() if (r:=json.loads(line))['type']=='window']
    ignore={'emitted_at_s','computation_seconds','capture_timing'}
    assert [{k:v for k,v in r.items() if k not in ignore} for r in windows]==replay
    capsys.readouterr()


def test_confirmation_counts_distinct_adjacent_windows_and_labels_retention():
    display = HoldLastEstimate(6, confirmation_step=2)
    first = state(bpm=75)
    for now in (12.5, 12.9):
        pending = display.update(first, now)
        assert pending['bpm'] is None and pending['signal_quality']['percent'] is None
    assert first['bpm'] == 75
    assert display.update(state(2, bpm=78), 14.5)['bpm'] == 78
    held = display.update(state(4, bpm=94), 16.5)
    assert held['status'] == 'retained' and held['bpm'] == 78
    assert held['latest_window']['bpm'] == 94
    assert display.update(state(6, bpm=96), 18.5)['bpm'] == 96
    assert display.update(state(12, bpm=96), 24.5)['bpm'] is None


def test_confirmation_clears_on_stall_rejection_and_new_session_without_hold():
    display = HoldLastEstimate(0, confirmation_step=2)
    display.update(state(), 12.5)
    second = state(2)
    assert display.update(second, 14.5)['status'] == 'estimate'
    display.update(dict(second, status='capture_stalled', bpm=None), 15.5)
    assert display.update(second, 15.6)['bpm'] is None
    assert display.update(state(4), 16.5)['bpm'] is None
    display.update(state(6, reason='spectral_rejection'), 18.5)
    assert display.update(state(8), 20.5)['bpm'] is None
    assert display.update(state(10, session=1), 22.5)['bpm'] is None


def test_live_median_uses_distinct_fresh_windows_and_preserves_raw_bpm():
    display = HoldLastEstimate(smooth_readings=True)
    for start, bpm, expected in [(0, 60, 60), (2, 60, 60), (4, 75, 60), (6, 75, 75)]:
        given = state(start, bpm=bpm)
        for now in (start+12.5, start+12.6):
            shown = display.update(given, now)
            assert shown['bpm'] == expected
            assert shown['measurement_bpm'] == given['bpm'] == bpm
            assert shown['latest_window']['bpm'] == bpm
            assert shown['display_median_windows'] == min(3, start//2+1)
    held = display.update(state(8, reason='spectral_rejection'), 20.5)
    assert held['status'] == 'retained' and held['bpm'] == 75
    assert display.update(state(12, reason='spectral_rejection'), 24.5)['bpm'] is None


def test_live_median_expires_and_clears_on_face_loss_even_with_hold_disabled():
    display = HoldLastEstimate(0, smooth_readings=True)
    display.update(state(0, bpm=60), 12.5)
    display.update(state(2, bpm=60), 14.5)
    gap = state(4, reason='spectral_rejection')
    assert display.update(gap, 16.5)['bpm'] is None
    assert display.update(state(10, bpm=90), 22.5)['bpm'] == 90
    interrupted = dict(state(10), status='waiting_for_face', bpm=None)
    display.update(interrupted, 23.)
    assert display.update(state(12, bpm=60), 24.5)['display_median_windows'] == 1
    assert display.update(state(0, bpm=80, session=1), 25.)['bpm'] == 80
