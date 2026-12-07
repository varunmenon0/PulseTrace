"""Compare a local recording with manual pulse marks; no sensor-accuracy claim."""
import argparse
import json
from pathlib import Path

import numpy as np

from pulsetrace.peak_reference import window_rate
from record_validation_session import ClockedVideo,digest,load_session
from validate_independent_baseline import (ROOT,PROTOCOL as BASELINE_PROTOCOL,IndependentPOS,checked_blob,
    collect,compare,metrics,upstream_cropper,write)


class ManualReference:
    def __init__(self,peaks):
        self.peaks=np.asarray(peaks,float)
        if self.peaks.ndim!=1 or not np.isfinite(self.peaks).all() or np.any(np.diff(self.peaks)<=0):
            raise ValueError('Manual marks must be finite and strictly increasing')

    def __call__(self,start,end):
        result=dict(bpm=None,warning=None,overlapping_intervals=0,kind='manual_marks',sensor_quality=False)
        if start is None or end is None or not np.isfinite([start,end]).all() or end-start<10:
            return dict(result,warning='No complete ten-second comparison support')
        if len(self.peaks)<2:return dict(result,warning='No usable manual pulse marks')
        rate=window_rate(self.peaks,start,end,reference_offset=0.)
        count=int(np.sum((self.peaks[:-1]<end)&(self.peaks[1:]>start)))
        if rate['bpm'] is None:return dict(result,warning=rate['warning'],overlapping_intervals=count)
        if count<6:return dict(result,warning='Fewer than six marked intervals',overlapping_intervals=count)
        return dict(result,bpm=rate['bpm'],overlapping_intervals=count)


def manual_differences(rows):
    value=metrics(rows)
    rename=dict(mae_bpm='mean_absolute_difference_bpm',max_error_bpm='maximum_absolute_difference_bpm',
        scorable_windows='windows_with_manual_comparison',nominal_reference_valid_windows='nominal_windows_with_usable_marks',
        coverage='manual_comparison_coverage')
    return dict(lanes={name:{rename.get(k,k):v for k,v in item.items()} for name,item in value['lanes'].items()},
        common_windows=value['common_windows'],common_mean_absolute_difference_bpm=value['common_mae_bpm'],
        scope='Differences from human-entered marks include annotation and input-delivery error; not clinical or sensor-validated accuracy')


def run(folder,output,upstream,assets,model):
    folder,output=Path(folder),Path(output)
    if output.exists():raise ValueError('Choose a new analysis folder')
    session,frames,marks=load_session(folder)
    spec=json.loads(BASELINE_PROTOCOL.read_text())
    registry=json.loads((ROOT/'examples/extraction-experiments/recovery-runtime.json').read_text())
    for name in ('BaseLoader.py','haarcascade_frontalface_default.xml'):
        if digest(assets/name)!=registry['assets'][name]['sha256']:raise ValueError('Crop asset differs: '+name)
    checked_blob(upstream/'UBFC-rPPG_UNSUPERVISED.yaml',spec['upstream_git_blobs']['UBFC-rPPG_UNSUPERVISED.yaml'])
    independent=IndependentPOS(upstream)
    cropper=upstream_cropper(assets/'BaseLoader.py',assets/'haarcascade_frontalface_default.xml',spec['upstream_git_blobs']['BaseLoader.py'])
    samples,windows,crops,capture=collect(folder,output/'capture',model,assets/'haarcascade_frontalface_default.xml',cropper,
        reader_factory=lambda path:ClockedVideo(path,frames),allow_crop_failure=True)
    rows=compare(samples,windows,independent,crop_rgb=crops,reference_provider=ManualReference(marks))
    differences=manual_differences(rows)
    for row in rows:
        for outcome in row['outcomes'].values():
            outcome['difference_from_manual_bpm']=outcome.pop('error_bpm')
    report=dict(type='manual_camera_validation',recording=session,recording_sha256=digest(folder/'session.json'),
        model_sha256=digest(model),analysis_script_sha256=digest(Path(__file__)),
        baseline_script_sha256=digest(Path(__file__).with_name('validate_independent_baseline.py')),
        capture=capture,reference_marks=len(marks),reference_offset_s=0.,
        reference_state='manual marks available' if len(marks)>=2 else 'no usable manual marks; camera-only diagnosis',
        evidence_scope='Synthetic instrumentation fixture' if session.get('synthetic') else 'Local video with coarse, unvalidated human pulse marks',
        differences=differences,windows=rows,
        independent_source_parity=dict(source_calls=len(independent.differences),max_abs_difference=max(independent.differences,default=None)),
        limitations=['Host read-completion and input-callback times, not synchronized sensor exposure/PPG timestamps',
            'Human delay, missed/extra clicks and input polling can affect the comparison; no lag is fitted',
            'Tapping can induce pulse-synchronous motion; agreement with marks does not establish a physiological signal',
            'No displayed BPM guides marks; every mark is retained and invalid intervals withhold comparisons',
            'Both methods use identical recorded frames, original motion support and unchanged filters/rules',
            'Static crop failure remains a missing alternative, without full-frame substitution',
            'No live estimator change or automatic selection'])
    write(output/'comparison.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--upstream',type=Path,default=Path('outputs/baseline-validation-upstream'))
    parser.add_argument('--assets',type=Path,default=Path('models/recovery'))
    parser.add_argument('--model',type=Path,default=Path('models/face_landmarker.task'))
    args=parser.parse_args();report=run(args.recording,args.output,args.upstream,args.assets,args.model)
    print(json.dumps(report['differences'],indent=2))
