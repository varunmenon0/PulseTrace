"""Paired noise-screen ablation; old reports and default estimators stay unchanged."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import signal

from benchmark_validity_controls import fixture
from benchmark_recovery import write_json
from benchmark_ubfc import sha256_file
from pulsetrace.noise import prepare_noise_test,screen_noise
from pulsetrace.recovery import uniform_indices,score_waveform
from pulsetrace.signal import pulse_source


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('outputs/noise-screen'))
    args=p.parse_args();root=Path(__file__).resolve().parents[1]
    oldpath=Path('outputs/validity-controls/summary.json');oldhash=sha256_file(oldpath)
    old=json.loads(oldpath.read_text())
    protocol=json.loads(Path('examples/extraction-experiments/validity-protocol.json').read_text())
    spec=json.loads(Path('examples/extraction-experiments/validity-fixtures.json').read_text())
    with np.load('outputs/recovery-benchmark/subject20/frames.npz') as a:base=a['faces'][0]
    if hashlib.sha256(base.tobytes()).hexdigest()!=spec['base_crop_sha256']:raise ValueError('Fixture identity changed')
    rows=[]
    for row in old['cases']:
        t,frames,rgb,bg=fixture(base,row['condition'],spec,protocol['synthetic_controls'])
        digest=hashlib.sha256(frames.tobytes()+rgb.tobytes()+(b'missing' if bg is None else bg.tobytes())).hexdigest()
        if digest!=row['input_sha256']:raise ValueError('Paired fixture changed')
        test=prepare_noise_test(t,rgb)
        rows.append(dict(condition=row['condition'],input_sha256=digest,
            methods={name:dict(previous=m['combined'],screen=screen_noise(m['combined'],test)) for name,m in row['methods'].items()}))
    naturalpath=Path('outputs/reference-validity/summary.json');naturalhash=sha256_file(naturalpath)
    natural=json.loads(naturalpath.read_text());baseline=json.loads(Path('outputs/recovery-benchmark/summary.json').read_text())
    expected=[f'subject{n}' for n in (20,22,23,24,25)]
    if ([r['recording'] for r in natural['records']]!=expected or
        [r['recording'] for r in baseline['records']]!=expected or len(old['cases'])!=115 or
        any(len(a['windows'])!=len(b['windows']) for a,b in zip(natural['records'],baseline['records']))):
        raise ValueError('Complete fixed cohorts and matched window counts required')
    windows=[]
    for record,original in zip(natural['records'],baseline['records']):
        if record['recording']!=original['recording']:raise ValueError('Cohort changed')
        with np.load(Path('outputs/recovery-benchmark')/record['recording']/'frames.npz') as a:
            t,skin=a['time'].copy(),a['skin'].copy()
        for row,prior in zip(record['windows'],original['windows']):
            test=None
            if 'matched_support' in prior:
                chosen=np.flatnonzero((t>=prior['original_analysis_start_s'])&(t<=prior['original_analysis_end_s']))
                grid,near=uniform_indices(t[chosen]);indices=chosen[near]
                if hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest()!=prior['matched_support']['input_indices_sha256']:
                    raise ValueError('Frame support changed')
                test=prepare_noise_test(grid,skin[indices])
            methods={}
            for name,d in row['estimates'].items():
                previous=d['combined'];screen=screen_noise(previous['bpm'],test)
                methods[name]=dict(previous=previous,screen=screen,
                    error_bpm=previous['contact_error_bpm'] if screen['bpm'] is not None else None)
            windows.append(dict(recording=record['recording'],start_s=row['start_s'],reference_bpm=row['nominal_contact']['bpm'],methods=methods))
    correlated=[];t=np.arange(360)/30
    for phi in (.9,.99):
        for seed in (1009,1013):
            rng=np.random.default_rng(seed);x=signal.lfilter([1],[1,-phi],rng.normal(size=(360,3)),axis=0)
            rgb=np.array([120.,110.,90.])*(1+.002*x/x.std(axis=0))
            raw=score_waveform(t,pulse_source(rgb,30.,'pos')).bpm
            correlated.append(dict(phi=phi,seed=seed,raw_bpm=raw,screen=screen_noise(raw,prepare_noise_test(t,rgb))))
    synthetic={}
    for name in old['summary']:
        pos=[r for r in rows if r['condition']['pulse_bpm'] is not None];neg=[r for r in rows if r['condition']['pulse_bpm'] is None]
        synthetic[name]=dict(pulse_present=len(pos),pulse_absent=len(neg),
            previous_correct=sum(r['methods'][name]['previous'] is not None and abs(r['methods'][name]['previous']-r['condition']['pulse_bpm'])<=5 for r in pos),
            retained_correct=sum(r['methods'][name]['screen']['bpm'] is not None and abs(r['methods'][name]['screen']['bpm']-r['condition']['pulse_bpm'])<=5 for r in pos),
            previous_false=sum(r['methods'][name]['previous'] is not None for r in neg),
            retained_false=sum(r['methods'][name]['screen']['bpm'] is not None for r in neg))
    public={}
    for name in natural['summary']:
        eligible=[r for r in windows if r['reference_bpm'] is not None]
        errors=[r['methods'][name]['error_bpm'] for r in eligible if r['methods'][name]['error_bpm'] is not None]
        public[name]=dict(nominal_windows=len(windows),reference_valid_windows=len(eligible),scorable_windows=len(errors),
            coverage=len(errors)/len(eligible) if eligible else 0,
            mae_bpm=float(np.mean(np.abs(errors))) if errors else None,
            max_error_bpm=float(np.max(np.abs(errors))) if errors else None)
    result=dict(protocol_sha256=sha256_file(Path('examples/extraction-experiments/noise-protocol.json')),
        source_sha256={str(p.relative_to(root)):sha256_file(p) for p in (Path(__file__).resolve(),root/'src/pulsetrace/noise.py')},
        inputs=dict(controls=oldhash,natural=naturalhash),synthetic=synthetic,public=public,
        cases=rows,windows=windows,correlated_noise_controls=correlated,
        fresh_cohort_evaluated=False,promotion='Not promoted: localized light and colored noise remain possible; automatic references unreviewed')
    result['public_per_recording']={record['recording']:{name:dict(
        reference_valid_windows=sum(r['reference_bpm'] is not None for r in windows if r['recording']==record['recording']),
        scorable_windows=sum(r['methods'][name]['error_bpm'] is not None for r in windows if r['recording']==record['recording']))
        for name in natural['summary']} for record in natural['records']}
    result['synthetic_by_case']={case:{name:dict(
        previous_candidates=sum(r['methods'][name]['previous'] is not None for r in rows if r['condition']['case']==case),
        retained_candidates=sum(r['methods'][name]['screen']['bpm'] is not None for r in rows if r['condition']['case']==case))
        for name in old['summary']} for case in sorted({r['condition']['case'] for r in rows})}
    if sha256_file(oldpath)!=oldhash or sha256_file(naturalpath)!=naturalhash:raise ValueError('Prior report changed')
    write_json(args.output/'summary.json',result)
    print(json.dumps(dict(synthetic=synthetic,public=public,correlated=correlated)),flush=True)


if __name__=='__main__':main()
