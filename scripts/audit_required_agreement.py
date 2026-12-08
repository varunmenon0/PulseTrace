"""Paired replay of required POS/green support; never selects frequencies by reference."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from pulsetrace.agreement import METHOD_AGREEMENT_TOLERANCE_BPM
from pulsetrace.live import replay_samples


def sha256(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def events(path):
    return [r for line in path.read_text().splitlines() if (r:=json.loads(line)).get('type')=='window']


def summary(rows,lane):
    eligible=[r for r in rows if (r['nominal_reference'] or {}).get('bpm') is not None]
    errors=[r[lane]['difference_bpm'] for r in eligible if r[lane]['difference_bpm'] is not None]
    returned=[r[lane]['bpm'] for r in rows if r[lane]['bpm'] is not None]
    return dict(total_windows=len(rows),returned_windows=len(returned),
        status_counts=dict(Counter(r[lane]['status'] for r in rows)),
        returned_range=[min(returned),max(returned)] if returned else None,
        nominal_reference_eligible_windows=len(eligible),comparable_windows=len(errors),
        reference_comparison_coverage=len(errors)/len(eligible) if eligible else None,
        mean_absolute_difference_bpm=float(np.mean(np.abs(errors))) if errors else None,
        maximum_absolute_difference_bpm=max(map(abs,errors),default=None))


def run(report_path,output):
    report_path,output=Path(report_path),Path(output)
    if output.exists():raise ValueError('Choose a new audit directory')
    report=json.loads(report_path.read_text());source=report_path.parent/'capture/samples.jsonl'
    if report.get('type') not in ('manual_camera_validation','independent_baseline_validation'):
        raise ValueError('Use an explicitly referenced validation report')
    with source.open() as file:header=json.loads(file.readline())['metadata']['configuration']
    if (header.get('agreement_policy')!='flag' or header.get('primary_source')!='face-skin'
            or header.get('stability_policy','off')!='off'):
        raise ValueError('Audit requires original face-skin/flag decisions with stability off')
    replay_samples(source,output/'baseline',verify=True)
    baseline=events(output/'baseline/stream.jsonl')
    if baseline!=events(source.parent/'stream.jsonl'):raise ValueError('Original baseline replay changed')
    replay_samples(source,output/'required',agreement_policy='require',verify=True)
    required=events(output/'required/stream.jsonl')
    if len(baseline)!=len(required) or len(baseline)!=len(report['windows']):
        raise ValueError('Paired window schedule changed')
    rows=[]
    for old,new,reference in zip(baseline,required,report['windows']):
        # Only the missing-green presentation decision may change. In particular,
        # compare all raw results, quality, support, timing and rejection fields.
        expected=deepcopy(old)
        expected['quality']['method_agreement']['policy']='require'
        if old['raw_bpm'] is not None and old['quality']['face_skin_green']['bpm'] is None:
            expected.update(status='uncertain',display_status='uncertain',bpm=None,display_bpm=None,
                unavailable_reason='insufficient_method_support')
        if new!=expected:raise ValueError('Required agreement changed more than its declared display decision')
        original=reference['outcomes']['current_face_pos']
        if (old['start_s']!=reference['start_s'] or old['end_s']!=reference['end_s']
                or old['status']!=original['status'] or old['bpm']!=original['bpm']):
            raise ValueError('Validation report does not match archived decisions')
        nominal,actual=reference['nominal_reference'],reference['actual_reference']
        valid=(nominal or {}).get('bpm') is not None and (actual or {}).get('bpm') is not None
        def outcome(row):
            return dict(status=row['status'],bpm=row['bpm'],raw_bpm=row['raw_bpm'],
                reason=row['unavailable_reason'],
                difference_bpm=row['bpm']-actual['bpm'] if valid and row['bpm'] is not None else None)
        rows.append(dict(start_s=old['start_s'],end_s=old['end_s'],
            support=reference['support'],selected_indices_sha256=reference['selected_indices_sha256'],
            nominal_reference=nominal,actual_reference=actual,baseline=outcome(old),required=outcome(new)))
    common=[r for r in rows if r['baseline']['difference_bpm'] is not None and r['required']['difference_bpm'] is not None]
    result=dict(type='required_agreement_audit',source_sha256=sha256(source),
        input_report_sha256=sha256(report_path),script_sha256=sha256(Path(__file__)),
        reference_kind='coarse human pulse marks' if report['type']=='manual_camera_validation' else 'automatic contact waveform beats',
        original_replay_identical=True,raw_and_support_identical=True,
        configuration=dict(policy='require',tolerance_bpm=METHOD_AGREEMENT_TOLERANCE_BPM),
        runtime_source_sha256={name:sha256(Path(__file__).resolve().parents[1]/'src/pulsetrace'/name)
            for name in ('agreement.py','streaming.py','live.py','signal.py','face_skin.py')},
        baseline=summary(rows,'baseline'),required=summary(rows,'required'),
        common_comparable_windows=len(common),
        common_window_differences_identical=all(r['baseline']['difference_bpm']==r['required']['difference_bpm'] for r in common),
        newly_withheld_windows=sum(r['baseline']['bpm'] is not None and r['required']['bpm'] is None for r in rows),
        windows=rows,limitations=['Exploratory analysis on already inspected recordings; not a holdout',
            'Same frames, RGB, filters, support, motion exclusions, cutoff and five-BPM tolerance',
            'A lower accepted-set difference can result from discarding usable readings; show coverage',
            'Shared RGB means two-method agreement cannot independently validate a human pulse',
            'Overlapping windows are not independent trials; no live default promotion'])
    (output/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True,action='append')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    names=[p.parent.name for p in args.report]
    if len(set(names))!=len(names):parser.error('Input report directory names must be unique')
    if args.output.exists():parser.error('Choose a new audit directory')
    for name,path in zip(names,args.report):
        result=run(path,args.output/name)
        print(json.dumps(dict(session=name,baseline=result['baseline'],required=result['required'])),flush=True)
