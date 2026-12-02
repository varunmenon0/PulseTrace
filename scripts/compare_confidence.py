"""Matched spectral-concentration cutoff study; never tunes to expected BPM."""
import json
from pathlib import Path

import numpy as np

from audit_recovery_reference import contact_waveform
from benchmark_recovery import write_json
from benchmark_ubfc import load_reference,sha256_file
from benchmark_validity_controls import conditions,fixture
from compare_reference_sources import windows
from evaluate_real_recovery import reference_window
from pulsetrace.contact_reference import automatic_reference,contact_segments
from pulsetrace.lighting import build_reference
from pulsetrace.patches import PATCHES,consensus
from pulsetrace.pipeline import Extraction
from pulsetrace.regional_quality import build_regional_comparison
from pulsetrace.sample_archive import SampleReader
from pulsetrace.signal import analyze,prepare_series,pulse_source
from pulsetrace.recovery import score_waveform
from pulsetrace.validity import image_observation,withhold


def candidate(t,rgb,threshold,method='pos'):
    try:return analyze(t,rgb,min_peak_fraction=threshold,method=method).bpm
    except ValueError:return None


def metrics(rows,key):
    result={}
    for ref in ('device','contact'):
        eligible=[r for r in rows if r[ref+'_nominal'] is not None]
        errors=[r[key]-r[ref+'_actual'] for r in eligible if r[key] is not None and r[ref+'_actual'] is not None]
        result[ref]=dict(nominal_windows=len(rows),reference_valid_windows=len(eligible),scorable=len(errors),
            mae=float(np.mean(np.abs(errors))) if errors else None,max_error=float(np.max(np.abs(errors))) if errors else None)
    return result


def main():
    output=Path('outputs/confidence-study');output.mkdir(parents=True,exist_ok=True)
    protocol=Path('examples/extraction-experiments/confidence-protocol.json')
    levels=json.loads(protocol.read_text())['thresholds'];public=[];private=[];controls=[]
    old=json.loads(Path('outputs/recovery-benchmark/summary.json').read_text())
    for n,oldrecord in zip((20,22,23,24,25),old['records']):
        name=f'subject{n}';folder=Path('outputs/recovery-data')/name
        if oldrecord['recording']!=name or sha256_file(folder/'ground_truth.txt')!=oldrecord['input']['identity']['ground_truth.txt']:
            raise ValueError('Recording/reference identity changed')
        with np.load(Path('outputs/recovery-benchmark')/name/'frames.npz') as a:
            groups={g:{k.split('__',1)[1]:a[k].copy() for k in a.files if k.startswith(g+'__')} for g in ('rgb','pixels','geometry','patch_rgb','patch_pixels')}
            e=Extraction(a['time'].copy(),groups['rgb'],groups['pixels'],None,{}, {},groups['geometry'],groups['patch_rgb'],groups['patch_pixels'])
        rt,rb=load_reference(folder/'ground_truth.txt');ct,cw=contact_waveform(folder/'ground_truth.txt');segments=contact_segments(ct,cw)
        reports=[build_regional_comparison(e,window_policy='continuous',min_peak_fraction=c) for c in levels]
        for i,base in enumerate(reports[0]['windows']):
            a,b=base['analysis_start_s'],base['analysis_end_s'];start,end=base['start_s'],base['end_s']
            actual_a,actual_b=None,None
            if a is not None:
                chosen=(e.time>=a)&(e.time<=b);grid,*_=prepare_series(e.time[chosen],np.ones((chosen.sum(),3)))
                actual_a,actual_b=float(grid[0]),float(grid[-1])
            row=dict(recording=name,start_s=start,end_s=end,
                device_nominal=reference_window(rt,rb,start,end),device_actual=reference_window(rt,rb,actual_a,actual_b),
                contact_nominal=automatic_reference(segments,start,end)['bpm'],contact_actual=automatic_reference(segments,actual_a,actual_b)['bpm'])
            for c,report in zip(levels,reports):
                r=report['windows'][i]
                if (r['analysis_start_s'],r['analysis_end_s'],r['usable_regions'])!=(a,b,base['usable_regions']):raise ValueError('Confidence changed motion support')
                for layout in ('three_regions','twelve_patches'):
                    value=r['methods']['pos'][layout]['regional_gate']['bpm_candidate'];row[f'{layout}/{c}']=value
                    if c==.35 and value!=oldrecord['windows'][i]['estimates']['original_'+layout]['bpm']:
                        raise ValueError('Original baseline candidate changed')
            public.append(row)
        print(name+' complete',flush=True)
    for name in ('webcam-test-4','webcam-test-5','webcam-lighting-1','webcam-tracking-1'):
        folder=Path('outputs')/name
        with SampleReader(folder/'samples.jsonl') as reader:samples=list(reader)
        archived=windows([json.loads(l) for l in (folder/'stream.jsonl').read_text().splitlines()])
        for row in archived:
            a,b=row['analysis_start_s'],row['analysis_end_s']
            chosen=[] if a is None else [s for s in samples if a<=s.time<=b]
            t=np.array([s.time for s in chosen]);usable=row['quality']['usable_regions_on_selected_support']
            result=dict(session=name,start_s=row['start_s'],estimates={})
            for method in ('pos','green'):
                for c in levels:
                    values={p:candidate(t,np.array([s.patch_rgb[p] for s in chosen]),c,method) if usable[PATCHES[p]] else None for p in PATCHES}
                    vote=consensus(values,PATCHES)['bpm_candidate'];result['estimates'][f'{method}/{c}']=vote
                    if c==.35 and vote!=row['quality']['pulse_methods'][method]['consensus']['bpm_candidate']:raise ValueError('Archived baseline vote changed')
            private.append(result)
    config=json.loads(Path('examples/extraction-experiments/validity-protocol.json').read_text())
    spec=json.loads(Path('examples/extraction-experiments/validity-fixtures.json').read_text())
    with np.load('outputs/recovery-benchmark/subject20/frames.npz') as a:base=a['faces'][0]
    oldcontrols=json.loads(Path('outputs/validity-controls/summary.json').read_text())
    for condition,prior in zip(conditions(config),oldcontrols['cases']):
        if condition!=prior['condition']:raise ValueError('Fixture ordering changed')
        t,frames,rgb,bg=fixture(base,condition,spec,config['synthetic_controls'])
        image=image_observation(frames);background=build_reference(t,bg);estimates={}
        for c in levels:
            raw=score_waveform(t,pulse_source(rgb,30.,'pos'),min_peak_fraction=c).bpm
            if c==.35 and raw!=prior['methods']['pos']['raw']:raise ValueError('Control baseline changed')
            estimates[str(c)]=dict(raw=raw,protected=withhold(raw,image,background)['bpm'])
        controls.append(dict(condition=condition,estimates=estimates))
    summary={}
    for c in levels:
        pos=[r for r in controls if r['condition']['pulse_bpm'] is not None];neg=[r for r in controls if r['condition']['pulse_bpm'] is None]
        summary[str(c)]=dict(public={layout:metrics(public,f'{layout}/{c}') for layout in ('three_regions','twelve_patches')},
            private={m:sum(r['estimates'][f'{m}/{c}'] is not None for r in private) for m in ('pos','green')},
            latest_pos=sum(r['estimates'][f'pos/{c}'] is not None for r in private if r['session']=='webcam-tracking-1'),
            synthetic={view:dict(correct=sum(r['estimates'][str(c)][view] is not None and abs(r['estimates'][str(c)][view]-r['condition']['pulse_bpm'])<=5 for r in pos),
                wrong=sum(r['estimates'][str(c)][view] is not None and abs(r['estimates'][str(c)][view]-r['condition']['pulse_bpm'])>5 for r in pos),
                false_no_pulse=sum(r['estimates'][str(c)][view] is not None for r in neg)) for view in ('raw','protected')})
    root=Path(__file__).resolve().parents[1]
    result=dict(protocol_sha256=sha256_file(protocol),
                code_sha256={str(p.relative_to(root)):sha256_file(p) for p in [Path(__file__).resolve(),root/'src/pulsetrace/signal.py',root/'src/pulsetrace/regional_quality.py']},
                source_report_sha256=sha256_file(Path('outputs/recovery-benchmark/summary.json')),
                summary=summary,public=public,private=private,controls=controls,
                caveats='Private votes have no synchronized per-window reference; automatic contact labels unreviewed; spectral concentration is not calibrated confidence',fresh_cohort_evaluated=False)
    write_json(output/'summary.json',result);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
