"""Paired filter-only replay of saved averages; no human accuracy claim."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_reference_sources import windows
from pulsetrace.live import replay_samples
from pulsetrace.patches import PATCHES,consensus
from pulsetrace.recovery import PROFILES,analyze_filtered
from pulsetrace.sample_archive import SampleReader


def compare(source,output):
    if source.parent.resolve()==output.resolve():raise ValueError('Choose a separate output directory')
    with SampleReader(source) as reader:header=reader.header;samples=list(reader)
    if header['metadata']['configuration']['consensus']!='patch':raise ValueError('Frozen patch consensus required')
    original=[json.loads(line) for line in (source.parent/'stream.jsonl').read_text().splitlines()]
    replay_samples(source,output/'original-replay')
    replay=[json.loads(line) for line in (output/'original-replay/stream.jsonl').read_text().splitlines()]
    if windows(original)!=windows(replay):raise ValueError('Original replay changed')
    rows=[]
    for row in windows(replay):
        a,b=row['analysis_start_s'],row['analysis_end_s']
        chosen=[] if a is None else [s for s in samples if a<=s.time<=b]
        t=np.array([s.time for s in chosen]);usable=row['quality']['usable_regions_on_selected_support']
        estimates={};supports=set()
        for method in ('pos','green'):
            estimates[method]={}
            for profile in PROFILES:
                details={}
                for name in PATCHES:
                    rgb=np.array([s.patch_rgb[name] for s in chosen])
                    try:
                        result=analyze_filtered(t,rgb,profile,method=method)
                        supports.add((float(result.time[0]),float(result.time[-1]),len(result.time)))
                        details[name]=dict(bpm=result.bpm,peak_fraction=result.peak_fraction,warnings=result.warnings)
                    except ValueError as exc:details[name]=dict(bpm=None,error=str(exc))
                vote=consensus({n:d['bpm'] if usable[PATCHES[n]] else None for n,d in details.items()},PATCHES)
                estimates[method][profile]=dict(patches=details,consensus=vote)
            if estimates[method]['baseline']['consensus']['bpm_candidate']!=row['quality']['pulse_methods'][method]['consensus']['bpm_candidate']:
                raise ValueError('Filter baseline differs from archived engine')
        if len(supports)>1:raise ValueError('Filter profiles changed waveform support')
        rows.append(dict(start_s=row['start_s'],end_s=row['end_s'],analysis_start_s=a,analysis_end_s=b,
                         usable_regions=usable,estimates=estimates))
    report=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),original_replay_identical=True,
        original_baseline_votes_identical=True,total_windows=len(rows),windows=rows,
        available={m:{p:sum(r['estimates'][m][p]['consensus']['bpm_candidate'] is not None for r in rows)
                      for p in PROFILES} for m in ('pos','green')},
        reference_status='No synchronized per-window pulse reference; counts cannot select the most accurate filter',
        comparison='Same RGB, source, timestamps, masks, selected support, 40-200 band, edge trim, Welch scoring and consensus; only detrending/order varied')
    (output/'filter-comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if len({s.parent.name for s in args.samples})!=len(args.samples):raise ValueError('Session names must be unique')
    results=[]
    for source in args.samples:
        report=compare(source,args.output/source.parent.name)
        results.append(dict(session=source.parent.name,windows=report['total_windows'],available=report['available']))
        print(json.dumps(results[-1]),flush=True)
    (args.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':main()
