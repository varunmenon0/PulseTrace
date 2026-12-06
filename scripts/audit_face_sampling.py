"""Compare optional face masks on identical archived support; no live changes."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_stream_session import canonical_windows
from pulsetrace.agreement import method_agreement
from pulsetrace.face_sampling import CONFIG,METHODS
from pulsetrace.face_skin import compare_window
from pulsetrace.live import replay_samples
from pulsetrace.sample_archive import SampleReader


def run(source,output):
    source,output=Path(source),Path(output)
    if output.resolve()==source.parent.resolve():raise ValueError('Choose a separate analysis folder')
    summary=json.loads(source.with_name('stream-summary.json').read_text())
    config=summary.get('face_sampling_comparison',{})
    if config.get('configuration')!=CONFIG:raise ValueError('Recording lacks the fixed paired sampling configuration')
    sidecar=source.with_name('face-sampling.jsonl')
    for path,key in ((source,'samples_sha256'),(sidecar,'log_sha256')):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=config.get(key):
            raise ValueError('Paired sampling files do not match completed-session checksums')
    records=[json.loads(line) for line in sidecar.read_text().splitlines()]
    if (not records or records[0].get('type')!='face_sampling_session'
            or records[0].get('configuration')!=CONFIG):
        raise ValueError('Unknown paired sampling configuration')
    with SampleReader(source) as reader:header=reader.header;samples=list(reader)
    if header['metadata'].get('face_sampling_comparison',{}).get('configuration')!=CONFIG:
        raise ValueError('Archive and sidecar configurations differ')
    cfg=header['metadata']['configuration']
    if (cfg.get('primary_source')!='face-skin' or cfg.get('stability_policy','off')!='off'
            or cfg.get('agreement_policy')!='flag'):
        raise ValueError('Audit requires larger-face POS, agreement flag, and stability off')
    records=records[1:]
    if len(records)!=len(samples):raise ValueError('Paired sampling counts differ')
    variants={name:[] for name in METHODS}
    for sample,record in zip(samples,records):
        if (record.get('type')!='face_sampling_comparison' or record.get('time_s')!=sample.time
                or set(record.get('methods',{}))!=set(METHODS)):
            raise ValueError('Paired sampling timestamps or methods differ')
        for name in METHODS:
            item=record['methods'][name];rgb=np.asarray(item.get('rgb'),float)
            pixels=item.get('pixels');status=item.get('status')
            if rgb.shape!=(3,) or isinstance(pixels,bool) or not isinstance(pixels,(int,float)):
                raise ValueError('Invalid paired color/area')
            if status=='available':
                valid=np.isfinite(rgb).all() and (rgb>0).all() and np.isfinite(pixels) and pixels>=30 and item.get('reason') is None
            elif status=='unavailable':
                valid=np.isnan(rgb).all() and pixels==0 and item.get('reason') in ('face_not_tracked','invalid_face_geometry','invalid_rgb')
            else:valid=False
            if not valid:raise ValueError('Invalid paired measurement')
            variants[name].append(replace(sample,face_skin=dict(item,rgb=rgb)))
    original=[r for line in source.with_name('stream.jsonl').read_text().splitlines() if (r:=json.loads(line))['type']=='window']
    if len(original)!=summary['finalized_windows']:raise ValueError('Window count differs from summary')
    output.mkdir(parents=True,exist_ok=False)
    replay=replay_samples(source,output/'baseline-replay',verify=True)
    repeated=[r for line in (output/'baseline-replay/stream.jsonl').read_text().splitlines() if (r:=json.loads(line))['type']=='window']
    if canonical_windows(original)!=canonical_windows(repeated):raise ValueError('Baseline replay differs')
    rows=[]
    for old in original:
        q=old['quality']
        row=dict(start_s=old['start_s'],end_s=old['end_s'],
            analysis_start_s=q.get('selected_support_start_s'),analysis_end_s=q.get('selected_support_end_s'),
            usable_regions=q['usable_regions_on_selected_support'])
        outcomes={}
        for name,data in dict(baseline=samples,**variants).items():
            estimates={m:compare_window(data,row,method=m,window_policy=cfg['window_policy'],
                min_peak_fraction=cfg.get('min_peak_fraction',.35)) for m in ('pos','green')}
            p,g=estimates['pos']['bpm'],estimates['green']['bpm']
            check=method_agreement(g,p);uncertain=p is not None and check['status']=='method_disagreement'
            outcomes[name]=dict(status='unavailable' if p is None else 'uncertain' if uncertain else 'estimate',
                raw_bpm=p,display_bpm=None if uncertain else p,methods=estimates)
            if name=='baseline':
                for m in ('pos','green'):
                    if estimates[m]!=q['face_skin_'+m]:raise ValueError('Baseline support or spectrum changed')
                if outcomes[name]['display_bpm']!=old['bpm'] or outcomes[name]['status']!=old['status']:
                    raise ValueError('Baseline display decision changed')
        rows.append(dict(start_s=old['start_s'],end_s=old['end_s'],session=old['session'],outcomes=outcomes))
    report=dict(type='paired_face_sampling_audit',configuration=CONFIG,
        samples_sha256=config['samples_sha256'],log_sha256=config['log_sha256'],
        baseline_reproduced=True,batch_parity=replay['batch_parity'],frames_saved=False,
        counts={name:dict(Counter(r['outcomes'][name]['status'] for r in rows)) for name in ('baseline',*METHODS)},
        windows=rows,limitation='Same original frames, filters and baseline motion/support exclusions. No reference BPM input, accuracy ranking, automatic selection or live promotion.')
    (output/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(run(args.samples,args.output)['counts'],indent=2))
