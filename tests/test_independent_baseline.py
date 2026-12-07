import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


@pytest.fixture
def validation():
    folder=Path(__file__).parents[1]/'scripts';sys.path.insert(0,str(folder))
    try:
        spec=importlib.util.spec_from_file_location('independent_baseline_validation',folder/'validate_independent_baseline.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    finally:sys.path.remove(str(folder))
    return module


def test_metrics_keep_missing_and_reference_invalid_windows_in_their_correct_denominators(validation):
    def item(bpm,error):return dict(status='unavailable' if bpm is None else 'estimate',bpm=bpm,error_bpm=error)
    rows=[dict(nominal_reference=dict(bpm=96),outcomes=dict(a=item(98,2),b=item(100,4),c=item(None,None))),
          dict(nominal_reference=dict(bpm=120),outcomes=dict(a=item(121,1),b=item(None,None),c=item(120,0))),
          dict(nominal_reference=dict(bpm=None),outcomes=dict(a=item(130,None),b=item(130,None),c=item(130,None)))]
    result=validation.metrics(rows)
    assert result['lanes']['a']['nominal_reference_valid_windows']==2
    assert result['lanes']['a']['status_counts']=={'estimate':3}
    assert result['lanes']['a']['scorable_windows']==2 and result['lanes']['a']['mae_bpm']==1.5
    assert result['lanes']['b']['coverage']==.5 and result['lanes']['c']['coverage']==.5
    assert result['common_windows']==0
    assert all(v is None for v in result['common_mae_bpm'].values())


def test_unreferenced_personal_data_never_gets_an_accuracy_score(validation):
    result=validation.metrics([dict(nominal_reference=None,outcomes=dict(pos=dict(status='estimate',bpm=96.,error_bpm=None)))])
    assert result['lanes']['pos']['coverage'] is None
    assert result['lanes']['pos']['mae_bpm'] is None
    assert result['lanes']['pos']['max_error_bpm'] is None


def test_changed_upstream_file_is_refused(validation,tmp_path):
    path=tmp_path/'upstream.py';path.write_bytes(b'test content\n')
    expected='d670460b4b4aece5915caf5c68d12f560a9fe3e4'
    assert validation.checked_blob(path,expected)==expected
    path.write_bytes(b'changed content\n')
    with pytest.raises(ValueError,match='differs'):validation.checked_blob(path,expected)


def synthetic_capture():
    from test_face_skin_live import paired_samples
    from pulsetrace.streaming import PulseStream
    data=list(paired_samples());engine=PulseStream(primary_source='face-skin',comparison_diagnostics=False,
        agreement_policy='flag',step_seconds=2.)
    rows=[]
    for sample in data:
        if 16<sample.time<16.1:
            for value in sample.geometry.values():value[2]=.1
        rows.extend(r.to_dict() for r in engine.push(sample))
    return data,rows


def test_pairing_preserves_gates_support_and_reference_is_computed_before_predictions(validation,monkeypatch):
    from pulsetrace.signal import pulse_source
    data,windows=synthetic_capture();calls=[];original=validation.analyze
    def reference(segments,start,end):
        calls.append(('reference',start));return dict(bpm=96.)
    def analyze(*args,**kwargs):
        assert len([c for c in calls if c[0]=='reference'])>=2
        return original(*args,**kwargs)
    monkeypatch.setattr(validation,'automatic_reference',reference)
    monkeypatch.setattr(validation,'analyze',analyze)
    independent=type('Source',(),{'source':staticmethod(lambda rgb,fs:pulse_source(rgb,fs,'pos'))})()
    rows=validation.compare(data,windows,independent,crop_rgb=np.zeros((len(data),3)),segments=[])
    assert len(rows)==len(windows)==4
    assert rows[0]['outcomes']['current_face_pos']['bpm']==rows[0]['outcomes']['independent_face_pos']['bpm']
    assert rows[0]['outcomes']['independent_fixed_crop_pos']['reason']=='missing_selected_samples'
    assert rows[-1]['outcomes']['current_face_pos']['reason']=='original_quality_exclusions'
    assert rows[-1]['outcomes']['independent_face_pos']['reason']=='original_quality_exclusions'
    assert rows[-1]['outcomes']['independent_fixed_crop_pos']['reason']=='original_quality_exclusions'


def test_unpaired_crop_measurements_fail_before_comparison(validation):
    data,windows=synthetic_capture()
    with pytest.raises(ValueError,match='match every original frame'):
        validation.compare(data,windows,None,crop_rgb=np.ones((len(data)-1,3)))
