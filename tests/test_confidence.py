import numpy as np
import pytest
from pulsetrace.signal import analyze


def test_threshold_is_configurable_without_changing_waveform_or_default():
    t=np.arange(360)/30;rgb=100+np.random.default_rng(2).normal(size=(360,3))
    permissive=analyze(t,rgb,method='green',min_peak_fraction=0)
    assert permissive.bpm is not None and 0<permissive.peak_fraction<.99
    below=analyze(t,rgb,method='green',min_peak_fraction=permissive.peak_fraction/2)
    above=analyze(t,rgb,method='green',min_peak_fraction=(1+permissive.peak_fraction)/2)
    assert below.bpm==permissive.bpm and above.bpm is None
    np.testing.assert_array_equal(above.pulse,below.pulse)
    default=analyze(t,rgb,method='green');explicit=analyze(t,rgb,method='green',min_peak_fraction=.35)
    assert default.bpm==explicit.bpm and default.warnings==explicit.warnings


@pytest.mark.parametrize('cutoff',[-.1,1.1,float('nan'),True])
def test_invalid_threshold_rejected(cutoff):
    with pytest.raises(ValueError,match='min_peak_fraction'):analyze(np.arange(360)/30,np.ones((360,3)),min_peak_fraction=cutoff)


def test_lower_threshold_does_not_admit_a_flat_signal():
    assert analyze(np.arange(360)/30,np.ones((360,3)),min_peak_fraction=0).bpm is None


def test_stream_replay_persists_cutoff_and_batch_matches(tmp_path):
    from test_streaming import samples
    from pulsetrace.streaming import PulseStream
    from pulsetrace.live import configuration,verify_batch,replay_samples
    from pulsetrace.sample_archive import SampleWriter
    import json
    engine=PulseStream(min_peak_fraction=.30)
    data=list(samples(seconds=14));readings=[r for s in data for r in engine.push(s)]
    assert configuration(engine)['min_peak_fraction']==.30
    assert 'min_peak_fraction' not in configuration(PulseStream())
    assert verify_batch({0:data},readings,engine)['passed']
    source=tmp_path/'samples.jsonl'
    with SampleWriter(source,dict(configuration=configuration(engine),synthetic=True)) as writer:
        for sample in data:writer.write(sample)
    replay_samples(source,tmp_path/'replayed',verify=True)
    header=json.loads((tmp_path/'replayed/stream.jsonl').read_text().splitlines()[0])
    assert header['configuration']['min_peak_fraction']==.30
