import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from pulsetrace.reference_sources import (METHODS,analyze_reference,common_prefix_length,
                                        chrom_reference_source,pos_sum_control)
from pulsetrace.signal import analyze,pulse_source,prepare_series


def fixture(bpm=84.,fs=30.,seconds=16.):
    t=np.arange(round(fs*seconds))/fs
    rgb=np.array([160.,110.,80.])+np.sin(2*np.pi*bpm/60*t)[:,None]*[.6,3.,.2]
    return t,rgb


@pytest.mark.parametrize('method',METHODS)
@pytest.mark.parametrize('bpm',[48.,84.,126.])
def test_clean_pulse_within_reference_chrom_band(method,bpm):
    t,rgb=fixture(bpm,fs=15.)
    result=analyze_reference(t,rgb,method)
    assert result.bpm==pytest.approx(bpm,abs=2.)
    grid,_,fs,_,_=prepare_series(t,rgb)
    assert len(result.time)==common_prefix_length(len(grid),fs)


def test_all_methods_use_exact_common_support_and_do_not_mutate_inputs():
    t,rgb=fixture(seconds=12.3);original=rgb.copy()
    results=[analyze_reference(t,rgb,m) for m in METHODS]
    assert len(results[0].time)<len(t)
    for r in results[1:]:np.testing.assert_array_equal(r.time,results[0].time)
    np.testing.assert_array_equal(rgb,original)
    direct=analyze(t,rgb)
    assert direct.time[-1]>results[0].time[-1]  # Original analysis keeps its original support.


@pytest.mark.parametrize('method',METHODS)
def test_short_common_prefix_rejects_instead_of_zero_padding(method):
    t,rgb=fixture(seconds=10.05)
    with pytest.raises(ValueError,match='Common source support'):analyze_reference(t,rgb,method)


def test_sum_control_reverses_only_overlap_division_and_reference_chrom_has_no_padded_tail():
    _,rgb=fixture(seconds=12.3)
    length=round(1.6*30)
    summed,averaged=pos_sum_control(rgb,30.),pulse_source(rgb,30.)
    assert summed[0]==averaged[0] and summed[-1]==averaged[-1]
    assert summed[length]==pytest.approx(averaged[length]*length)
    assert len(chrom_reference_source(rgb,30.))==common_prefix_length(len(rgb),30.)<len(rgb)


@pytest.mark.parametrize('method',METHODS)
def test_flat_signals_abstain_without_nan(method):
    t,rgb=fixture();rgb[:]=100.
    result=analyze_reference(t,rgb,method)
    assert result.bpm is None and np.isfinite(result.pulse).all()


@pytest.fixture(scope='module')
def comparison():
    import sys
    folder=Path(__file__).parents[1]/'scripts';sys.path.insert(0,str(folder))
    try:
        spec=importlib.util.spec_from_file_location('reference_comparison',folder/'compare_reference_sources.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    finally:sys.path.remove(str(folder))
    return module


def test_natural_comparison_preserves_session_resets_and_separates_original_baseline(comparison,tmp_path):
    from test_streaming import samples
    from pulsetrace.streaming import PulseStream
    from pulsetrace.live import configuration
    from pulsetrace.sample_archive import SampleWriter
    engine=PulseStream(window_policy='continuous');readings=[]
    source=tmp_path/'capture/samples.jsonl'
    with SampleWriter(source,dict(configuration=configuration(engine),synthetic=True)) as writer:
        for sample in [*samples(14),*samples(14,origin=17.)]:
            writer.write(sample);readings.extend(r.to_dict() for r in engine.push(sample))
    events=source.parent/'stream.jsonl';events.write_text('\n'.join(json.dumps(r) for r in readings)+'\n')
    report=comparison.natural(source,tmp_path/'paired')
    assert report['original_face_replay_identical']
    assert len(report['windows'])==2 and report['windows'][1]['session']==1
    for row in report['windows']:
        assert row['original_raw_votes']['pos'] is not None
        assert row['paired_waveform_support']['end_s']<=row['original_selected_end_s']
        assert row['paired_waveform_support']['end_s']-row['paired_waveform_support']['start_s']>=10
    with pytest.raises(ValueError,match='separate output'):comparison.natural(source,source.parent)
    bad=json.loads(events.read_text().splitlines()[0]);bad['bpm']=170.
    events.write_text(json.dumps(bad)+'\n')
    with pytest.raises(ValueError,match='replay changed'):comparison.natural(source,tmp_path/'bad')


def test_unpinned_reference_file_is_rejected_before_loading_functions(tmp_path):
    path=Path(__file__).parents[1]/'scripts/verify_reference_sources.py'
    spec=importlib.util.spec_from_file_location('reference_verification',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    source=tmp_path/'POS_WANG.py';source.write_text('raise RuntimeError("must not execute")\n')
    with pytest.raises(ValueError,match='pinned Git blob'):module.load_functions(source,('POS_WANG',),{})
