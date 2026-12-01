"""Frozen, paired source-stage experiment. Natural reports remain private."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

from compare_extraction import stress_fixture, stress_summary
from pulsetrace.live import replay_samples
from pulsetrace.patches import PATCHES,consensus
from pulsetrace.reference_sources import METHODS,analyze_reference,common_prefix_length
from pulsetrace.sample_archive import SampleReader,provenance
from pulsetrace.signal import prepare_series


def estimate(t,rgb,method):
    if not len(rgb) or not np.isfinite(rgb).all() or not (rgb>0).all():
        return dict(bpm=None,error='Missing or invalid selected RGB')
    try:result=analyze_reference(t,rgb,method)
    except ValueError as exc:return dict(bpm=None,error=str(exc))
    return dict(bpm=result.bpm,peak_fraction=result.peak_fraction,warnings=result.warnings,
                sample_rate=result.sample_rate,
                waveform_start_s=float(result.time[0]),waveform_end_s=float(result.time[-1]),
                waveform_samples=len(result.time))


def synthetic(protocol):
    conditions=list(product(range(len(protocol['base_colors'])),range(len(protocol['relative_pulse_colors'])),
        protocol['rates_bpm'],protocol['fps'],protocol['profiles'],protocol['seeds']))
    conditions.extend((b,None,None,f,p,s) for b,f,p,s in product(range(len(protocol['base_colors'])),
        protocol['fps'],protocol['negative_controls'],protocol['seeds']))
    rows=[]
    for base,direction,bpm,fps,profile,seed in conditions:
        t,rgb=stress_fixture(protocol,base,direction,bpm,fps,profile,seed)
        estimates={m:estimate(t,rgb,m) for m in METHODS}
        support={(v['waveform_start_s'],v['waveform_end_s'],v['waveform_samples']) for v in estimates.values()
                 if 'waveform_samples' in v}
        if len(support)>1:raise ValueError('Paired methods returned different waveform support')
        rows.append(dict(base_color_index=base,pulse_color_index=direction,injected_bpm=bpm,fps=fps,
            profile=profile,seed=seed,input_sha256=hashlib.sha256(t.tobytes()+rgb.tobytes()).hexdigest(),estimates=estimates))
    return dict(synthetic=True,fixture_level='RGB means only; not encoded video or tracking',
                metrics=stress_summary(rows,METHODS),cases=rows)


def windows(events):
    return [{k:v for k,v in row.items() if k not in ('emitted_at_s','computation_seconds','capture_timing')}
            for row in events if row.get('type')=='window']


def natural(source,output):
    source,output=Path(source),Path(output)
    if output.resolve()==source.parent.resolve():raise ValueError('Choose a separate output folder')
    with SampleReader(source) as reader:
        header=reader.header;samples=list(reader)
    if header['metadata']['configuration']['consensus']!='patch':
        raise ValueError('Frozen comparison requires patch consensus')
    original=[json.loads(l) for l in (source.parent/'stream.jsonl').read_text().splitlines()]
    replay_samples(source,output/'original-replay')
    replayed=[json.loads(l) for l in (output/'original-replay/stream.jsonl').read_text().splitlines()]
    if windows(original)!=windows(replayed):raise ValueError('Original face-window replay changed')
    rows=[]
    for row in windows(replayed):
        start,end=row['analysis_start_s'],row['analysis_end_s']
        selected=[] if start is None else [s for s in samples if start<=s.time<=end]
        t=np.array([s.time for s in selected]);support=None
        if selected:
            try:
                grid,_,fs,_,_=prepare_series(t,np.ones((len(t),3)))
                count=common_prefix_length(len(grid),fs)
                if grid[count-1]-grid[0]>=10:
                    support=dict(start_s=float(grid[0]),end_s=float(grid[count-1]),samples=count)
            except ValueError:pass
        usable=row['quality']['usable_regions_on_selected_support']
        outcomes={}
        for method in METHODS:
            patches={name:estimate(t,np.array([s.patch_rgb[name] for s in selected]),method) for name in PATCHES}
            for detail in patches.values():
                if 'waveform_samples' in detail and (support is None or detail['waveform_samples']!=support['samples'] or
                    detail['waveform_start_s']!=support['start_s'] or detail['waveform_end_s']!=support['end_s']):
                    raise ValueError('Patch waveform support differs from paired support')
            eligible={n:d['bpm'] if usable[PATCHES[n]] else None for n,d in patches.items()}
            outcomes[method]=dict(patches=patches,consensus=consensus(eligible,PATCHES))
        rows.append(dict(session=row['session'],start_s=row['start_s'],end_s=row['end_s'],
            original_selected_start_s=start,original_selected_end_s=end,paired_waveform_support=support,
            original_usable_regions=usable,original_display_bpm=row['bpm'],
            original_raw_votes={m:row['quality']['pulse_methods'][m]['consensus']['bpm_candidate'] for m in ('pos','green')},
            methods=outcomes))
    report=dict(synthetic=header['metadata'].get('synthetic',False),original_face_replay_identical=True,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),windows=rows,
        original_raw_available={m:sum(r['original_raw_votes'][m] is not None for r in rows) for m in ('pos','green')},
        paired_available={m:sum(r['methods'][m]['consensus']['bpm_candidate'] is not None for r in rows) for m in METHODS},
        reference_status='No independent per-window pulse reference; no human accuracy or preferred method selected')
    (output/'source-comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,default=Path(__file__).parents[1]/'examples/extraction-experiments/reference-protocol.json')
    parser.add_argument('--samples',type=Path,action='append',default=[])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();data=args.protocol.read_bytes();protocol=json.loads(data)
    if tuple(protocol['methods'])!=METHODS:raise ValueError('Protocol methods differ from fixed comparison')
    if any(args.output.resolve()==p.parent.resolve() for p in args.samples):raise ValueError('Choose a separate output folder')
    if len({p.parent.name for p in args.samples})!=len(args.samples):raise ValueError('Session folder names must be unique')
    from pulsetrace import reference_sources
    evidence=dict(protocol=protocol,protocol_sha256=hashlib.sha256(data).hexdigest(),provenance=provenance(),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       (Path(__file__),Path(reference_sources.__file__),Path(__file__).with_name('compare_extraction.py'))})
    result=synthetic(protocol);result.update(**evidence)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'synthetic-comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['metrics'],indent=2),flush=True)
    for path in args.samples:
        report=natural(path,args.output/path.parent.name)
        report.update(**evidence)
        (args.output/path.parent.name/'source-comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(session=path.parent.name,original=report['original_raw_available'],paired=report['paired_available'])),flush=True)


if __name__=='__main__':main()
