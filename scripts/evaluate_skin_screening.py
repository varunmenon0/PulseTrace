"""Fixed synthetic pixel-screening challenges; not natural-video pulse validation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from pulsetrace.agreement import method_agreement
from pulsetrace.controlled import ControlledTracker
from pulsetrace.recovery import skin_mean
from pulsetrace.signal import analyze
from pulsetrace.skin_screening import CONFIG,SkinGlareComparison,original_mask


def run(output):
    output=Path(output)
    if output.exists():raise ValueError('Choose a new synthetic-report folder')
    image=np.full((160,200,3),[80.,110.,150.]);points=ControlledTracker().detect(image,0)
    points[(points==0).all(axis=1)]=[100,80]
    mask=original_mask(image,points);indices=np.flatnonzero(mask);half=len(indices)//2
    cases=[]
    for fps in (15,30):
        for base in ((70.,50.,40.),(150.,110.,80.),(210.,180.,150.)):
            for bpm in (48.,84.,126.,174.):cases.append(dict(kind='pulse',fps=fps,base=base,injected_bpm=bpm))
            cases.append(dict(kind='flat',fps=fps,base=base,injected_bpm=None))
        for bpm in (48.,84.,126.,174.):
            cases.append(dict(kind='clipped_patch_pulse',fps=fps,base=(150.,110.,80.),injected_bpm=bpm))
        for kind in ('threshold_crossing_no_pulse','moving_glare_no_pulse'):
            cases.append(dict(kind=kind,fps=fps,base=(150.,110.,80.),injected_bpm=None))
    results=[]
    for case in cases:
        times=np.arange(0,12.8,1/case['fps']);sampler=SkinGlareComparison()
        traces=dict(baseline=[],skin_glare=[]);details=[]
        for time in times:
            rgb=np.array(case['base'])
            if case['injected_bpm'] is not None:
                rgb=rgb+np.sin(2*np.pi*case['injected_bpm']/60*time)*np.array([.6,3.,.2])
            frame=np.broadcast_to(rgb[::-1],image.shape).copy();flat=frame.reshape(-1,3)
            if case['kind']=='clipped_patch_pulse':flat[indices[:len(indices)//3]]=255
            if case['kind']=='threshold_crossing_no_pulse':
                oscillation=2*np.sin(2*np.pi*2.1*time)
                boundary_blue=2*(77-128+.168736*150+.331264*100)
                flat[indices[:half]]=[boundary_blue+oscillation,100,150]
                flat[indices[half:2*half]]=[100-oscillation,120,160]
            if case['kind']=='moving_glare_no_pulse':
                count=round(len(indices)*(.2+.1*np.sin(2*np.pi*2.1*time)))
                flat[indices[:count]]=255
            raw,_=skin_mean(frame,points);item=sampler.sample(frame,points,float(time))['methods']['skin_glare']
            traces['baseline'].append(raw);traces['skin_glare'].append(item['rgb']);details.append(item['screening'])
        outcomes={}
        for name,trace in traces.items():
            rgb=np.asarray(trace,float);methods={}
            if not np.isfinite(rgb).all():
                outcomes[name]=dict(status='unavailable',display_bpm=None,reason='missing_selected_samples',methods={})
                continue
            for method in ('pos','green'):
                result=analyze(times,rgb,method=method,min_seconds=11.9)
                methods[method]=dict(bpm=result.bpm,peak_fraction=result.peak_fraction,warnings=result.warnings)
            pos,green=methods['pos']['bpm'],methods['green']['bpm']
            disagree=method_agreement(green,pos)['status']=='method_disagreement'
            status='unavailable' if pos is None else 'uncertain' if disagree else 'estimate'
            display=pos if status=='estimate' else None
            outcomes[name]=dict(status=status,display_bpm=display,methods=methods,
                absolute_error_bpm=abs(display-case['injected_bpm']) if display is not None and case['injected_bpm'] is not None else None)
        results.append(dict(**case,outcomes=outcomes,
            rgb_sha256={name:hashlib.sha256(np.asarray(trace,dtype='<f8').tobytes()).hexdigest() for name,trace in traces.items()},
            retained_fraction_range=[min(d['retained_fraction'] for d in details),max(d['retained_fraction'] for d in details)],
            max_classification_flip_fraction=max(d['classification_flip_fraction'] or 0 for d in details)))
    groups={}
    for kind,selector in (('pulse_present',lambda c:c['injected_bpm'] is not None),
                          ('pulse_absent',lambda c:c['injected_bpm'] is None)):
        chosen=[c for c in results if selector(c)]
        groups[kind]=dict(cases=len(chosen),counts={name:dict(Counter(c['outcomes'][name]['status'] for c in chosen)) for name in traces})
    root=Path(__file__).resolve().parents[1]
    report=dict(type='synthetic_skin_screening_challenge',configuration=CONFIG,groups=groups,cases=results,
        source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
            ('scripts/evaluate_skin_screening.py','src/pulsetrace/skin_screening.py','src/pulsetrace/recovery.py','src/pulsetrace/signal.py','src/pulsetrace/agreement.py')},
        support='Same 12.8-second RGB support per pair; identical POS/green, resampling, filters, band, cutoff and disagreement flag; missing samples withhold the full comparison',
        limitation='Rendered floating-point color/geometry fixtures only. No human pulse, camera, tracking, skin-diversity, accuracy or throughput validation. Never tune defaults using these rates.')
    output.mkdir(parents=True)
    (output/'synthetic-screening.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(run(args.output)['groups'],indent=2))
