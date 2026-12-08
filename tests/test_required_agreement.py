from copy import deepcopy
import json

import pytest

from pulsetrace.cli import main
from pulsetrace.display_hold import HoldLastEstimate
from pulsetrace.live import configuration,replay_samples,verify_batch
from pulsetrace.sample_archive import SampleWriter
from pulsetrace.streaming import PulseStream
from test_face_skin_live import CONFIG
from test_live_stability import skin_samples


def missing_green(monkeypatch):
    import pulsetrace.face_skin as skin
    original=skin.compare_window
    def compare(*args,**kwargs):
        result=original(*args,**kwargs)
        if kwargs.get('method')=='green':result.update(bpm=None,status='unavailable',reason='spectral_rejection')
        return result
    monkeypatch.setattr(skin,'compare_window',compare)


def test_missing_green_is_withheld_only_when_explicitly_required(monkeypatch):
    missing_green(monkeypatch);data=list(skin_samples(25))
    old=PulseStream(primary_source='face-skin',agreement_policy='flag')
    new=PulseStream(primary_source='face-skin',agreement_policy='require')
    before=[r.to_dict() for s in data for r in old.push(s)]
    after=[r.to_dict() for s in data for r in new.push(s)]
    assert len(before)==len(after)==3
    for a,b in zip(before,after):
        assert a['status']=='estimate' and a['bpm']==pytest.approx(84,abs=1)
        assert b['status']=='uncertain' and b['bpm'] is None
        assert b['unavailable_reason']=='insufficient_method_support' and b['raw_bpm']==a['raw_bpm']
        expected=deepcopy(a);expected['quality']['method_agreement']['policy']='require'
        expected.update(status='uncertain',display_status='uncertain',bpm=None,display_bpm=None,
            unavailable_reason='insufficient_method_support')
        assert b==expected
    state=new.state()
    assert new.uncertain_windows==new.estimated_windows==3
    assert state['signal_quality']['percent'] is None
    assert HoldLastEstimate().update(state,data[-1].time)['bpm'] is None


@pytest.mark.parametrize('bpm',[48,84,126,174])
def test_agreeing_synthetic_rates_preserve_every_estimate_and_support(bpm):
    data=list(skin_samples(19,bpm=bpm))
    old=PulseStream(primary_source='face-skin',agreement_policy='flag')
    new=PulseStream(primary_source='face-skin',agreement_policy='require')
    before=[r.to_dict() for s in data for r in old.push(s)]
    readings=[r for s in data for r in new.push(s)]
    assert len(before)==len(readings)==2
    for a,reading in zip(before,readings):
        b=reading.to_dict();expected=deepcopy(a);expected['quality']['method_agreement']['policy']='require'
        assert b==expected and b['bpm']==pytest.approx(bpm,abs=1)
    assert verify_batch({0:data},readings,new)['passed']


def test_required_archive_restores_and_cli_can_explicitly_override_tolerance(tmp_path,monkeypatch):
    missing_green(monkeypatch);data=list(skin_samples(19))
    source=tmp_path/'source/samples.jsonl'
    engine=PulseStream(primary_source='face-skin',agreement_policy='require');expected=[]
    with SampleWriter(source,dict(configuration=configuration(engine),face_skin_diagnostic=CONFIG,synthetic=True)) as writer:
        for sample in data:writer.write(sample);expected.extend(engine.push(sample))
    result=replay_samples(source,tmp_path/'restored',verify=True)
    rows=[r for line in (tmp_path/'restored/stream.jsonl').read_text().splitlines() if (r:=json.loads(line))['type']=='window']
    assert rows==json.loads(json.dumps([r.to_dict() for r in expected]))
    assert result['estimated_windows']==0 and result['uncertain_windows']==2 and result['batch_parity']['passed']
    records=source.read_text().splitlines();header=json.loads(records[0]);header['metadata']['configuration']['agreement_tolerance_bpm']=6
    records[0]=json.dumps(header);source.write_text('\n'.join(records)+'\n')
    with pytest.raises(ValueError,match='tolerance'):replay_samples(source,tmp_path/'invalid')
    main(['replay-samples',str(source),'--agreement-policy','require','--output',str(tmp_path/'cli')])
    summary=json.loads((tmp_path/'cli/stream-summary.json').read_text())
    session=json.loads((tmp_path/'cli/stream.jsonl').read_text().splitlines()[0])
    assert session['configuration']['agreement_policy']=='require' and summary['estimated_windows']==0


def test_unconfirmed_candidates_do_not_seed_optional_stability_history(monkeypatch):
    missing_green(monkeypatch);data=list(skin_samples(37))
    engine=PulseStream(primary_source='face-skin',agreement_policy='require',stability_policy='flag')
    readings=[r for s in data for r in engine.push(s)]
    assert not engine.stability.temporal.history and engine.state()['bpm'] is None
    assert all(r.to_dict()['bpm'] is None for r in readings)
    assert verify_batch({0:data},readings,engine)['stability_causal_replay']


def test_missing_pos_never_falls_back_to_green_and_conflicts_remain_withheld(monkeypatch):
    import pulsetrace.face_skin as skin
    original=skin.compare_window
    for problem in ('missing_pos','conflict'):
        def compare(*args,**kwargs):
            result=original(*args,**kwargs)
            if problem=='missing_pos' and kwargs.get('method','pos')=='pos':
                result.update(bpm=None,status='unavailable',reason='spectral_rejection')
            if problem=='conflict' and kwargs.get('method')=='green':result['bpm']=150.
            return result
        monkeypatch.setattr(skin,'compare_window',compare)
        engine=PulseStream(primary_source='face-skin',agreement_policy='require')
        for sample in skin_samples(13):engine.push(sample)
        row=engine.latest.to_dict()
        assert row['bpm'] is None
        assert row['status']==('unavailable' if problem=='missing_pos' else 'uncertain')
        assert row['unavailable_reason']==('spectral_rejection' if problem=='missing_pos' else 'method_disagreement')


def test_periodic_colored_light_can_still_pass_both_methods():
    # These numeric RGB changes can be created by illumination alone, without a
    # human pulse. Agreement cannot identify their physiological origin.
    engine=PulseStream(primary_source='face-skin',agreement_policy='require')
    for sample in skin_samples(13,bpm=126):engine.push(sample)
    assert engine.latest.to_dict()['bpm']==pytest.approx(126,abs=1)


@pytest.mark.parametrize('command',[['webcam','--model','missing.task'],['replay','missing.mp4','--model','missing.task']])
def test_unsupported_source_fails_before_opening_tracker(command,monkeypatch):
    import pulsetrace.tracking
    monkeypatch.setattr(pulsetrace.tracking,'FaceTracker',lambda *a:pytest.fail('No camera/model access'))
    with pytest.raises(SystemExit):main([*command,'--primary-source','patches','--agreement-policy','require'])
    with pytest.raises(ValueError,match='face-skin'):PulseStream(agreement_policy='require')


@pytest.mark.parametrize("supports_pos", [False, True])
def test_regional_tiebreak_can_release_only_the_larger_face_candidate(monkeypatch, supports_pos):
    import pulsetrace.face_skin as skin

    original = skin.compare_window
    def disagree(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get('method') == 'green':
            result['bpm'] = 110.
        return result
    monkeypatch.setattr(skin, 'compare_window', disagree)
    from dataclasses import replace
    from pulsetrace.regions import REGIONS

    data = [
        replace(sample, rgb={name: alternate.face_skin['rgb'] for name in REGIONS})
        for sample, alternate in zip(skin_samples(19),
                                     skin_samples(19, bpm=84 if supports_pos else 110),
                                     strict=True)
    ]
    engine = PulseStream(primary_source='face-skin', agreement_policy='regional-tiebreak')
    readings = [r for s in data for r in engine.push(s)]
    assert readings and verify_batch({0: data}, readings, engine)['passed']
    for reading in readings:
        row = reading.to_dict()
        check = row['quality']['method_agreement']
        assert check['status'] == 'method_disagreement'
        assert check['regional_support'] is supports_pos
        assert row['raw_bpm'] == pytest.approx(84, abs=1)
        assert row['bpm'] == (row['raw_bpm'] if supports_pos else None)
