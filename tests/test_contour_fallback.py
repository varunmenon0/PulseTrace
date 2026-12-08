"""Live contour fallback and archive replay keep raw decisions visible."""
from dataclasses import replace
import json

import numpy as np
import pytest

from pulsetrace import face_skin
from pulsetrace.live import configuration, replay_samples
from pulsetrace.sample_archive import SampleWriter
from pulsetrace.streaming import PulseStream
from test_face_skin_live import CONFIG
from test_live_stability import skin_samples


@pytest.mark.parametrize("contour_bpm, recovered", [(84, True), (110, False)])
def test_live_fallback_and_sample_replay(tmp_path, monkeypatch, contour_bpm, recovered):
    original = face_skin.compare_window

    def reject_third_window(samples, row, **options):
        result = original(samples, row, **options)
        if row['start_s'] == 4 and options.get('method', 'pos') == 'pos':
            result.update(bpm=None, status='unavailable', reason='spectral_rejection', peak_fraction=.25)
        return result

    monkeypatch.setattr(face_skin, 'compare_window', reject_third_window)
    data = [replace(sample, contour_rgb=np.tile(contours.face_skin['rgb'], (3, 1)))
            for sample, contours in zip(skin_samples(17), skin_samples(17, bpm=contour_bpm), strict=True)]
    engine = PulseStream(primary_source='face-skin', agreement_policy='regional-tiebreak',
                         step_seconds=2, contour_fallback=True)
    archive = tmp_path/'samples.jsonl'
    rows = []
    metadata = dict(configuration=configuration(engine), face_skin_diagnostic=CONFIG,
                    contour_fallback=1, synthetic=True)
    with SampleWriter(archive, metadata) as writer:
        for sample in data:
            writer.write(sample)
            rows.extend(reading.to_dict() for reading in engine.push(sample))
    assert len(rows) == 3
    assert rows[-1]['raw_bpm'] is None
    diagnostic = rows[-1]['quality']['contour_fallback']
    assert diagnostic['status'] == ('accepted' if recovered else 'outside_recent_rate')
    assert diagnostic['bpm'] == pytest.approx(contour_bpm, abs=1)
    assert (engine.state()['bpm'] is not None) is recovered
    if recovered:
        assert engine.state()['signal_quality']['metric'] == 'contour_harmonic_power_fraction'
    summary = replay_samples(archive, tmp_path/'replay', verify=True)
    assert summary['contour_recovered_windows'] == int(recovered)
    assert summary['estimated_windows'] == 2+int(recovered)
    assert summary['raw_estimated_windows'] == 2
    saved = [r for line in (tmp_path/'replay/stream.jsonl').read_text().splitlines()
             if (r := json.loads(line))['type'] == 'window']
    assert saved == json.loads(json.dumps(rows))
