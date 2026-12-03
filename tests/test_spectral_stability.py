import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from pulsetrace.signal import analyze
from pulsetrace.spectral_stability import SPECTRA,analyze_spectrum,dpss_three,spectrum_detail,welch_two


def fixture(bpm=84):
    t=np.arange(360)/30
    return t,np.array([160.,110.,80.])+np.sin(2*np.pi*bpm/60*t)[:,None]*[.6,3.,.2]


@pytest.mark.parametrize('spectrum',SPECTRA)
@pytest.mark.parametrize('bpm',[48,84,126,174])
def test_clean_rate_and_identical_filtered_waveform(spectrum,bpm):
    t,rgb=fixture(bpm);saved=rgb.copy();baseline=analyze(t,rgb)
    actual=analyze_spectrum(t,rgb,spectrum=spectrum)
    assert actual.bpm==pytest.approx(bpm,abs=5)
    for name in ('time','pulse'):np.testing.assert_array_equal(getattr(actual,name),getattr(baseline,name))
    np.testing.assert_array_equal(rgb,saved)
    if spectrum=='baseline':
        assert actual.bpm==baseline.bpm and actual.peak_fraction==baseline.peak_fraction and actual.warnings==baseline.warnings
        for name in ('frequencies','power'):np.testing.assert_array_equal(getattr(actual,name),getattr(baseline,name))
    else:assert spectrum_detail(actual,spectrum)['periodograms'] in (2,3)


@pytest.mark.parametrize('spectrum',SPECTRA)
def test_flat_signal_is_not_a_candidate(spectrum):
    t,rgb=fixture();rgb[:]=100
    assert analyze_spectrum(t,rgb,spectrum=spectrum).bpm is None


def test_welch_two_matches_two_end_covering_density_periodograms():
    x=np.random.default_rng(9).normal(size=299);fs=29.97;length=2*len(x)//3
    f,p=welch_two(x,fs)
    first=signal.periodogram(x[:length],fs=fs,window='hann',nfft=4*length)[1]
    last=signal.periodogram(x[-length:],fs=fs,window='hann',nfft=4*length)[1]
    np.testing.assert_allclose(p,(first+last)/2,rtol=1e-13,atol=1e-14)


def test_multitaper_matches_explicit_fft_density_normalization():
    x=np.random.default_rng(12).normal(size=300);fs=30.
    f,p=dpss_three(x,fs)
    tapers=signal.windows.dpss(len(x),2,Kmax=3,sym=False,norm=2)
    power=abs(np.fft.rfft((x-x.mean())*tapers,n=4*len(x)))**2
    power/=fs*np.sum(tapers**2,axis=1)[:,None];power[:,1:-1]*=2
    np.testing.assert_allclose(f,np.fft.rfftfreq(4*len(x),d=1/fs))
    np.testing.assert_allclose(p,power.mean(axis=0),rtol=1e-12,atol=1e-14)


@pytest.mark.parametrize('adapter',[
    lambda x,fs:([0,1,2],[0,-1,2]),lambda x,fs:([0,2,1],[0,1,2]),
    lambda x,fs:([0,1,2],[0,np.nan,2]),lambda x,fs:([0,1,2],[[0,1,2]]),
    lambda x,fs:([0,.1,.2],[0,1,2])])
def test_invalid_research_spectrum_rejected(adapter):
    t,rgb=fixture()
    with pytest.raises(ValueError,match='spectrum|Spectrum'):analyze(t,rgb,_spectrum=adapter)


@pytest.fixture
def comparison(monkeypatch):
    path=Path(__file__).parents[1]/'scripts/compare_spectral_stability.py'
    monkeypatch.syspath_prepend(str(path.parent))
    spec=importlib.util.spec_from_file_location('spectral_comparison',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_natural_comparison_preserves_motion_rejections_and_baseline(comparison,tmp_path):
    from test_face_skin_live import paired_samples,CONFIG
    from pulsetrace.live import configuration
    from pulsetrace.sample_archive import SampleWriter
    from pulsetrace.streaming import PulseStream
    engine=PulseStream(primary_source='face-skin',agreement_policy='flag');rows=[]
    path=tmp_path/'samples.jsonl'
    with SampleWriter(path,dict(configuration=configuration(engine),face_skin_diagnostic=CONFIG,synthetic=True)) as writer:
        for sample in paired_samples():
            if sample.time>15:
                for name in sample.geometry:sample.geometry[name][2]=.1
            writer.write(sample);rows.extend(r.to_dict() for r in engine.push(sample))
    (tmp_path/'stream.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result=comparison.natural(path)
    assert result['baseline_matches_original'] and result['batch_parity']['passed']
    assert len(result['windows'])==2
    for spectrum in SPECTRA:
        assert result['windows'][0]['spectra'][spectrum]['display_bpm']==pytest.approx(90,abs=5)
        assert result['windows'][1]['spectra'][spectrum]['reason']=='original_quality_exclusions'


def test_protocol_and_controls_have_separate_denominators(comparison):
    p=json.loads((Path(__file__).parents[1]/'examples/extraction-experiments/spectral-stability-protocol.json').read_text())
    comparison.validate_protocol(p)
    p.update(base_colors=p['base_colors'][:1],relative_pulse_colors=p['relative_pulse_colors'][:1],
             rates_bpm=[84],fps=[30],profiles=['clean'],negative_controls=['flat','noise_only'],seeds=[307])
    result=comparison.synthetic(p)
    assert len(result['cases'])==3
    for spectrum in SPECTRA:
        assert result['metrics']['pulse_present'][spectrum]['cases']==1
        assert result['metrics']['pulse_absent']['flat'][spectrum]['cases']==1
        assert result['metrics']['pulse_absent']['flat'][spectrum]['spurious_displays']==0
    p['shared_processing']['min_peak_fraction']=.30
    with pytest.raises(ValueError,match='processing gate'):comparison.validate_protocol(p)
