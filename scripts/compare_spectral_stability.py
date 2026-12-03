"""Matched-support spectrum experiments; no camera access or live default changes."""
import argparse
from copy import deepcopy
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

from compare_extraction import stress_fixture
from pulsetrace.agreement import method_agreement
from pulsetrace.live import verify_batch
from pulsetrace.sample_archive import SampleReader,provenance
from pulsetrace.spectral_stability import SPECTRA,analyze_spectrum,spectrum_detail
from pulsetrace.streaming import PulseStream


def validate_protocol(p):
    if tuple(p['spectra'])!=SPECTRA or p['methods']!=['pos','green'] or p['seconds']!=12:
        raise ValueError('Protocol does not match the fixed spectral comparison')
    expected=dict(edge_trim_seconds=1,minimum_seconds=10,max_gap_seconds=.25,min_peak_fraction=.35,
                  peak_neighborhood_hz=.15,disagreement_tolerance_bpm=5)
    if any(p['shared_processing'].get(k)!=v for k,v in expected.items()):
        raise ValueError('Protocol changes a shared processing gate')


def estimate_pair(time,rgb,spectrum,*,min_seconds=10.):
    estimates={}
    for method in ('pos','green'):
        try:
            r=analyze_spectrum(time,rgb,spectrum=spectrum,method=method,min_seconds=min_seconds)
        except ValueError as exc:
            estimates[method]=dict(bpm=None,peak_fraction=None,reason='analysis_unavailable',detail=str(exc))
        else:
            estimates[method]=dict(bpm=r.bpm,peak_fraction=r.peak_fraction,
                reason=None if r.bpm is not None else 'spectral_rejection',warnings=r.warnings,
                analysis_start_s=float(r.time[0]),analysis_end_s=float(r.time[-1]),
                spectrum=spectrum_detail(r,spectrum))
    check=method_agreement(estimates['green']['bpm'],estimates['pos']['bpm'])
    bpm=estimates['pos']['bpm'];uncertain=bpm is not None and check['status']=='method_disagreement'
    return dict(methods=estimates,agreement=check,status='uncertain' if uncertain else 'unavailable' if bpm is None else 'estimate',
                raw_bpm=bpm,display_bpm=None if uncertain else bpm)


def metrics(rows,spectrum):
    displayed=[r for r in rows if r['spectra'][spectrum]['display_bpm'] is not None]
    errors=[abs(r['spectra'][spectrum]['display_bpm']-r['injected_bpm']) for r in displayed]
    return dict(cases=len(rows),displayed=len(displayed),correct_within_5_bpm=sum(e<=5 for e in errors),
                wrong_over_5_bpm=sum(e>5 for e in errors),abstained=len(rows)-len(displayed),
                displayed_mae_bpm=float(np.mean(errors)) if errors else None,
                displayed_max_error_bpm=max(errors) if errors else None)


def synthetic(p):
    cases=list(product(range(len(p['base_colors'])),range(len(p['relative_pulse_colors'])),
                       p['rates_bpm'],p['fps'],p['profiles'],p['seeds']))
    cases.extend((base,None,None,fps,profile,seed) for base,fps,profile,seed in
                 product(range(len(p['base_colors'])),p['fps'],p['negative_controls'],p['seeds']))
    rows=[]
    for base,direction,bpm,fps,profile,seed in cases:
        fixture_protocol=deepcopy(p)
        if profile=='low_snr':fixture_protocol['relative_noise_std']=p['low_snr_relative_noise_std']
        t,rgb=stress_fixture(fixture_protocol,base,direction,bpm,fps,profile,seed)
        # The injected rate is used only in generation/scoring, never in an estimator call.
        estimates={s:estimate_pair(t,rgb,s) for s in SPECTRA}
        rows.append(dict(base_color=base,pulse_color=direction,injected_bpm=bpm,fps=fps,profile=profile,seed=seed,
                         input_sha256=hashlib.sha256(t.tobytes()+rgb.tobytes()).hexdigest(),spectra=estimates))
    present=[r for r in rows if r['injected_bpm'] is not None]
    absent=[r for r in rows if r['injected_bpm'] is None]
    common=[r for r in present if all(r['spectra'][s]['display_bpm'] is not None for s in SPECTRA)]
    controls={profile:{s:dict(cases=sum(r['profile']==profile for r in absent),
        spurious_pos_candidates=sum(r['profile']==profile and r['spectra'][s]['raw_bpm'] is not None for r in absent),
        spurious_displays=sum(r['profile']==profile and r['spectra'][s]['display_bpm'] is not None for r in absent))
        for s in SPECTRA} for profile in p['negative_controls']}
    return dict(synthetic=True,level='RGB means only; not natural video or independent pulse validation',
        metrics=dict(pulse_present={s:metrics(present,s) for s in SPECTRA},
            common_displayed_set={s:metrics(common,s) for s in SPECTRA},
            profiles={profile:{s:metrics([r for r in present if r['profile']==profile],s) for s in SPECTRA} for profile in p['profiles']},
            pulse_absent=controls),cases=rows)


def natural(source):
    source=Path(source)
    with SampleReader(source) as reader:
        header=reader.header;samples=list(reader)
    config=header['metadata']['configuration']
    expected=dict(window_seconds=12.,step_seconds=6.,lookahead_seconds=.5,max_gap_seconds=.25)
    if (not header['metadata'].get('face_skin_diagnostic') or
        any(config.get(k)!=v for k,v in expected.items()) or config.get('min_peak_fraction',.35)!=.35):
        raise ValueError('Archive lacks larger-face data or differs from fixed timing/cutoff')
    if config.get('agreement_policy','off')!='flag':
        raise ValueError('This comparison requires the archived flag policy')
    engine=PulseStream(primary_source='face-skin',method='pos',consensus=config['consensus'],
        window_policy=config['window_policy'],agreement_policy='flag',max_samples=config.get('max_buffer_samples',10000))
    groups={};readings=[]
    for sample in samples:
        readings.extend(engine.push(sample));groups.setdefault(engine.session,[]).append(sample)
    audit=verify_batch(groups,readings,engine)
    original=[r for line in (source.parent/'stream.jsonl').open() if (r:=json.loads(line)).get('type')=='window']
    if len(original)!=len(readings):raise ValueError('Original finalized-window counts differ')
    rows=[]
    for reading,old in zip(readings,original):
        row=reading.to_dict();q=row['quality'];skin=q['face_skin_pos']
        if (old['session']!=reading.session or old['start_s']!=reading.start_s or
            old['quality']['face_skin_pos']!=skin):
            raise ValueError('Original larger-face diagnostic did not replay exactly')
        group=groups[reading.session]
        a,b=q['selected_support_start_s'],q['selected_support_end_s']
        chosen=([s for s in group if reading.start_s<=s.time<reading.end_s] if engine.window_policy=='full'
                else [] if a is None else [s for s in group if a<=s.time<=b])
        reason=skin['reason'] if skin['reason'] in ('original_quality_exclusions','no_selected_support','missing_face_skin_samples') else None
        variants={}
        for spectrum in SPECTRA:
            if reason:
                variants[spectrum]=dict(status='unavailable',raw_bpm=None,display_bpm=None,reason=reason,methods={})
            else:
                variants[spectrum]=estimate_pair([s.time for s in chosen],[s.face_skin['rgb'] for s in chosen],spectrum,
                                                 min_seconds=11.9 if engine.window_policy=='full' else 10.)
        baseline=variants['baseline']
        if baseline['raw_bpm']!=reading.bpm or baseline['display_bpm']!=row['bpm'] or baseline['status']!=row['status']:
            raise ValueError('Baseline spectral/display decision changed')
        if not reason:
            for method in ('pos','green'):
                actual=baseline['methods'][method];expected=q['face_skin_'+method]
                for key in ('bpm','peak_fraction','analysis_start_s','analysis_end_s'):
                    if actual.get(key)!=expected.get(key):raise ValueError('Baseline spectral fields changed')
        rows.append(dict(session=reading.session,start_s=reading.start_s,end_s=reading.end_s,
            selected_start_s=a,selected_end_s=b,selected_samples=len(chosen),original_reason=skin['reason'],
            input_sha256=hashlib.sha256(np.asarray([s.time for s in chosen]).tobytes()+
                np.asarray([s.face_skin['rgb'] for s in chosen if s.face_skin is not None]).tobytes()).hexdigest(),spectra=variants))
    return dict(synthetic=header['metadata'].get('synthetic',False),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        archived_configuration=config,batch_parity=audit,baseline_matches_original=True,
        reference='No synchronized pulse reference; no natural-session accuracy score or ranking',
        counts={s:{status:sum(r['spectra'][s]['status']==status for r in rows)
                   for status in ('estimate','uncertain','unavailable')} for s in SPECTRA},windows=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,default=Path(__file__).parents[1]/'examples/extraction-experiments/spectral-stability-protocol.json')
    parser.add_argument('--samples',type=Path,action='append',default=[])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();raw=args.protocol.read_bytes();p=json.loads(raw);validate_protocol(p)
    if any(args.output.resolve()==s.parent.resolve() for s in args.samples):
        raise ValueError('Preserve original recording folders; choose a separate output')
    args.output.mkdir(parents=True,exist_ok=True)
    from pulsetrace import signal,spectral_stability
    sources=[Path(__file__),Path(__file__).with_name('compare_extraction.py'),Path(signal.__file__),Path(spectral_stability.__file__)]
    common=dict(protocol=p,protocol_sha256=hashlib.sha256(raw).hexdigest(),provenance=provenance(),
        experiment_source_sha256={s.name:hashlib.sha256(s.read_bytes()).hexdigest() for s in sources})
    result=synthetic(p);result.update(common)
    (args.output/'synthetic.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    summary=dict(synthetic=result['metrics'],natural=[])
    for i,source in enumerate(args.samples,1):
        result=natural(source);result.update(common)
        (args.output/f'natural-{i}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        summary['natural'].append(dict(session=source.parent.name,counts=result['counts'],baseline_matches_original=result['baseline_matches_original']))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
