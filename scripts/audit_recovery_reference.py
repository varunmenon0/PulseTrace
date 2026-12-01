"""Exploratory contact-waveform audit; does not replace frozen device-label gates."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark_ubfc import sha256_file
from benchmark_recovery import PRIMARY,write_json
from pulsetrace.recovery import score_waveform


def contact_waveform(path):
    x=np.loadtxt(path)
    if x.ndim!=2 or x.shape[0]!=3 or not np.isfinite(x).all() or (np.diff(x[2])<0).any():
        raise ValueError('Invalid three-row contact-reference file')
    t,inverse=np.unique(x[2],return_inverse=True)
    return t,np.bincount(inverse,weights=x[0])/np.bincount(inverse)


def audit(report,data):
    rows=[]
    for recording in report['records']:
        if recording['status']!='completed':continue
        reference=data/recording['recording']/'ground_truth.txt'
        if sha256_file(reference)!=recording['input']['identity']['ground_truth.txt']:
            raise ValueError('Reference identity changed')
        rt,wave=contact_waveform(reference)
        for row in recording['windows']:
            # Every primary method shares this support, even if its spectrum is
            # rejected. Do not use camera BPM to select a reference peak or lag.
            d=next((v for k,v in row['estimates'].items() if k in PRIMARY and 'waveform_samples' in v),None)
            contact=None;reason=None
            if d is not None:
                start,end=d['waveform_start_s'],d['waveform_end_s']
                left=max(0,np.searchsorted(rt,start,side='right')-1)
                right=min(len(rt),np.searchsorted(rt,end,side='left')+1)
                if start<rt[0] or end>rt[-1] or np.any(np.diff(rt[left:right])>.25):
                    reason='Contact waveform missing, uncovered or gap >0.25s'
                else:
                    t=np.linspace(start,end,d['waveform_samples'])
                    contact=score_waveform(t,np.interp(t,rt,wave)).bpm
                    if contact is None:reason='Contact waveform spectral rejection'
            else:reason='No common selected support'
            rows.append(dict(recording=recording['recording'],start_s=row['start_s'],end_s=row['end_s'],
                frozen_nominal_reference_valid=row['nominal_reference_bpm'] is not None,
                contact_waveform_bpm=contact,reference_failure=reason,
                device_label_bpm=None if d is None else d['actual_support_reference_bpm'],
                camera={k:v['bpm'] for k,v in row['estimates'].items() if k in PRIMARY}))
    summaries={}
    for key in PRIMARY:
        common=[r for r in rows if r['frozen_nominal_reference_valid'] and r['contact_waveform_bpm'] is not None
                and r['camera'][key] is not None]
        differences=[r['camera'][key]-r['contact_waveform_bpm'] for r in common]
        summaries[key]=dict(common_reference_valid_windows=len(common),
            mae_vs_contact_waveform_bpm=float(np.mean(np.abs(differences))) if differences else None,
            max_difference_bpm=float(np.max(np.abs(differences))) if differences else None)
    return dict(status='Exploratory audit after inspecting regression failures; not a prespecified accuracy endpoint',
        method='Contact waveform first row, original elapsed timestamps, matching completed support, baseline 40-200 filtering/Welch; zero lag, no peak or offset fit',
        limitations=['Same assumed elapsed origin; hardware synchronization and mirror identity not independently verified',
                     'Contact waveform quality is not independently adjudicated; spectral HR is a diagnostic',
                     'Original device-label gates, failures, and untouched fresh cohort remain unchanged'],
        summary=summaries,windows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,default=Path('outputs/recovery-benchmark/summary.json'))
    p.add_argument('--data',type=Path,default=Path('outputs/recovery-data'))
    p.add_argument('--output',type=Path,default=Path('outputs/recovery-benchmark/reference-audit.json'))
    args=p.parse_args();result=audit(json.loads(args.report.read_text()),args.data)
    result['input_report_sha256']=sha256_file(args.report)
    write_json(args.output,result);print(json.dumps(result['summary']),flush=True)


if __name__=='__main__':main()
