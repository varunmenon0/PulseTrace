"""Paired fixed-protocol development replay and separate generated RGB controls.

Never opens a camera, loads human BPM labels, or changes the source recordings.
Full private diagnostics remain in ignored outputs/. Public reports contain only
generated fixture results and aggregate coverage, never recordings or RGB traces.
"""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from pulsetrace.live import verify_batch
from pulsetrace.live_stability import TemporalGuard
from pulsetrace.patches import PATCHES
from pulsetrace.regions import REGIONS
from pulsetrace.sample_archive import SampleReader, provenance
from pulsetrace.sampling import Sample
from pulsetrace.streaming import PulseStream


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'examples/live-stability/protocol.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(data, *, verify=False):
    engines = [PulseStream(primary_source='face-skin', agreement_policy='flag', stability_policy=p) for p in ('off', 'flag')]
    readings = [[], []]
    groups = {}
    for sample in data:
        for engine, rows in zip(engines, readings):
            rows.extend(engine.push(sample))
        if verify:
            groups.setdefault(engines[0].session, []).append(sample)
    off, on = [[r.to_dict() for r in rows] for rows in readings]
    if len(off) != len(on):
        raise AssertionError('Window schedule changed')
    for baseline, guarded in zip(off, on):
        restored = dict(guarded)
        restored['quality'] = dict(guarded['quality'])
        restored['quality'].pop('live_stability')
        restored.pop('withheld_reasons')
        for key in ('status', 'bpm', 'unavailable_reason', 'display_status', 'display_bpm'):
            restored[key] = baseline[key]
        if restored != baseline:
            raise AssertionError('Raw estimates, quality or intervals changed')
    report = dict(windows=len(off), raw_invariant=True, off=off, flag=on)
    for policy, rows in (('off', off), ('flag', on)):
        report[policy+'_counts'] = dict(status=dict(Counter(r['status'] for r in rows)),
            displayed=sum(r['bpm'] is not None for r in rows),
            reasons=dict(Counter(r['unavailable_reason'] for r in rows if r['unavailable_reason'])),
            first_display_available_at_s=next((r['available_at_s'] for r in rows if r['bpm'] is not None), None))
    if verify:
        report['batch_parity'] = verify_batch(groups, readings[1], engines[1])
    return report


def fixture(case, bpm, seconds=60):
    """Generated RGB/geometry, not video or measured human physiology."""
    end_bpm = {48:174, 84:126, 126:84, 174:48}[bpm]
    for t in np.arange(0, seconds, 1/30):
        phase = bpm*t/60
        if case == 'pulse_ramp': phase += .5*(end_bpm-bpm)*t*t/(60*seconds)
        if case == 'pulse_step': phase = (bpm*min(t,24)+end_bpm*max(0,t-24))/60
        pulse = np.sin(2*np.pi*phase)
        color = np.array([125, 95, 70.])
        rgb = color*(1+np.array([.006, .012, .003])*pulse)
        if case == 'startup_ramp': rgb *= .6+.4*min(t/4,1)
        if case == 'illumination_step': rgb *= 1.3 if t >= 24 else 1
        if case == 'low_rail': rgb *= .02
        if case == 'high_rail': rgb = np.array([252.,252.,252.])+np.array([.01,.03,.005])*pulse
        if case == 'no_pulse': rgb = color
        # lighting_only intentionally matches pulse-like RGB: a persistent color
        # interferer is indistinguishable to these observers without another source.
        yield Sample(float(t), {n:rgb.copy() for n in REGIONS}, {n:100. for n in REGIONS},
            {n:np.zeros(5) for n in REGIONS}, {n:rgb.copy() for n in PATCHES}, {n:30. for n in PATCHES},
            face_skin=dict(status='available',reason=None,rgb=rgb.copy(),pixels=1000))


def reference(case, bpm, row):
    if case in ('no_pulse', 'lighting_only'): return None
    a,b = row['analysis_start_s'],row['analysis_end_s']
    if a is None or b is None: return None
    end_bpm = {48:174,84:126,126:84,174:48}[bpm]
    if case == 'pulse_step':
        if a < 24 < b: return None  # A mixed step has no single stationary rate.
        return float(bpm if b <= 24 else end_bpm)
    if case == 'pulse_ramp': return float(bpm+(end_bpm-bpm)*(a+b)/(2*60))
    return float(bpm)


def synthetic(protocol):
    reports=[]
    for case in protocol['synthetic_cases']:
        for bpm in protocol['synthetic_rates_bpm']:
            report=paired(fixture(case,bpm))
            report.update(case=case,injected_bpm=None if case in ('no_pulse','lighting_only') else bpm,
                          modulation_bpm=bpm,synthetic=True)
            for policy in ('off','flag'):
                rows=report[policy]
                pairs=[(r,reference(case,bpm,r)) for r in rows]
                scorable=[(r,ref) for r,ref in pairs if ref is not None and r['bpm'] is not None]
                report[policy+'_score']=dict(total_windows=len(rows),
                    reference_valid_windows=sum(ref is not None for _,ref in pairs),
                    scorable=len(scorable),correct_within_5_bpm=sum(abs(r['bpm']-ref)<=5 for r,ref in scorable),
                    wrong_over_5_bpm=sum(abs(r['bpm']-ref)>5 for r,ref in scorable),
                    mae_bpm=float(np.mean([abs(r['bpm']-ref) for r,ref in scorable])) if scorable else None,
                    false_displays=sum(r['bpm'] is not None for r in rows) if case in ('no_pulse','lighting_only') else None,
                    transition_windows=sum(ref is None for _,ref in pairs) if case=='pulse_step' else 0)
            reports.append(report)
            print(f'synthetic {case} {bpm}: {report["off_counts"]["displayed"]} -> {report["flag_counts"]["displayed"]}/{report["windows"]}',flush=True)
    return reports


def candidate_controls():
    cases=dict(isolated_spike=[84,84,84,126,84,84,84],sustained_up=[84,84,84,126,126,126,126],
        sustained_down=[126,126,126,48,48,48,48],rapid_ramp=[48,48,48,70,90,110,130],
        bad_start=[140,84,84,85,84,84,84],missing=[84,84,84,126,None,126,126,126],
        stale=[84,84,84,None,None,None,None,126,126,126],face_loss=[84,84,84,84,84,84,84])
    result=[]
    for case,values in cases.items():
        guard=TemporalGuard();rows=[]
        for i,bpm in enumerate(values):
            if case=='face_loss' and i==3:guard.reset()
            end=12+6*i
            check=guard.evaluate(bpm,end-12,end)
            rows.append(dict(end_s=end,raw_bpm=bpm,display_bpm=None if check['withheld'] else bpm,check=check))
        result.append(dict(case=case,synthetic_candidate_sequence=True,windows=rows))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/live-stability-study')
    parser.add_argument('--synthetic-only',action='store_true')
    parser.add_argument('--natural-only',action='store_true')
    args=parser.parse_args()
    if args.synthetic_only and args.natural_only:parser.error('Choose at most one subset')
    protocol=json.loads(PROTOCOL.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    result=dict(protocol=protocol,protocol_sha256=digest(PROTOCOL),provenance=provenance(),
                evaluation_source_sha256=digest(Path(__file__)),natural=[],synthetic=[],candidate_controls=[])
    if not args.natural_only:
        result['candidate_controls']=candidate_controls()
        result['synthetic']=synthetic(protocol)
    if not args.synthetic_only:
        for name in protocol['natural_archives']:
            path=ROOT/'outputs'/name/'samples.jsonl'
            if not path.exists():
                result['natural'].append(dict(session=name,status='missing_archive'));continue
            with SampleReader(path) as reader:
                if not reader.header['metadata'].get('face_skin_diagnostic'):
                    result['natural'].append(dict(session=name,status='ineligible_no_larger_face_samples',source_sha256=digest(path)));continue
                report=paired(reader,verify=True)
            report.update(session=name,source_sha256=digest(path),synthetic=False,
                reference_status='No synchronized window reference; no human error score computed')
            result['natural'].append(report)
            print(f'natural {name}: {report["off_counts"]["displayed"]} -> {report["flag_counts"]["displayed"]}/{report["windows"]}',flush=True)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
