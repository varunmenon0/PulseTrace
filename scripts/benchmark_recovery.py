"""Frozen public-video recovery experiment; never changes camera defaults."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from benchmark_ubfc import load_reference,sha256_file
from evaluate_real_recovery import reference_window
from pulsetrace.pipeline import Extraction,extract_video
from pulsetrace.recovery import (PROFILES,EfficientPhysBackend,crop_face,first_face_box,
                                score_waveform,skin_mean,uniform_indices)
from pulsetrace.regional_quality import build_regional_comparison
from pulsetrace.signal import pulse_source
from pulsetrace.tracking import FaceTracker


ROOT=Path(__file__).resolve().parents[1]
PRIMARY=tuple(f'{source}/{profile}' for source in ('face_skin_POS','causal_EfficientPhys') for profile in PROFILES)
NATIVE=tuple('offline_native_EfficientPhys/'+p for p in PROFILES)
BASELINES=('original_three_regions','original_twelve_patches')


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def cache_inputs(folder,model,assets,registry):
    manifest=json.loads((folder/'source.json').read_text())
    hashes={}
    for name in ('vid.avi','ground_truth.txt'):
        path=folder/name;expected=manifest['files'][name]
        if path.stat().st_size!=expected['bytes'] or sha256_file(path)!=expected['sha256']:
            raise ValueError('Dataset checksum mismatch: '+str(path))
        hashes[name]=expected['sha256']
    hashes['landmarker']=sha256_file(model)
    hashes['cascade']=sha256_file(assets/'haarcascade_frontalface_default.xml')
    if hashes['cascade']!=registry['assets']['haarcascade_frontalface_default.xml']['sha256']:
        raise ValueError('Cascade checksum mismatch')
    hashes['extraction_code']={p.name:sha256_file(p) for p in
        (ROOT/'src/pulsetrace'/n for n in ('recovery.py','pipeline.py','sampling.py','tracking.py','regions.py','patches.py','subpixel.py'))}
    return hashes


def extract(folder,output,model,assets,registry):
    identity=cache_inputs(folder,model,assets,registry)
    cache,meta=output/'frames.npz',output/'frames.json'
    if cache.exists() and meta.exists() and json.loads(meta.read_text())['identity']==identity:
        with np.load(cache,allow_pickle=False) as a:
            groups={g:{k.split('__',1)[1]:a[k].copy() for k in a.files if k.startswith(g+'__')}
                    for g in ('rgb','pixels','geometry','patch_rgb','patch_pixels')}
            e=Extraction(a['time'].copy(),groups['rgb'],groups['pixels'],None,{},
                         json.loads(meta.read_text())['metadata'],groups['geometry'],groups['patch_rgb'],groups['patch_pixels'])
            return e,a['faces'].copy(),a['skin'].copy(),json.loads(meta.read_text())
    class Collector:
        def __init__(self,tracker):
            self.tracker=tracker;self.faces=[];self.skin=[];self.box=None
            self.cascade=cv2.CascadeClassifier(str(assets/'haarcascade_frontalface_default.xml'))
        def detect(self,bgr,t):
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            if self.box is None:self.box=first_face_box(rgb,self.cascade)
            self.faces.append(crop_face(rgb,self.box))
            points=self.tracker.detect(bgr,t)
            mean,_=skin_mean(bgr,points);self.skin.append(mean)
            if len(self.faces)%300==0:print(f'{folder.name}: extracted {len(self.faces)} frames',flush=True)
            return points
    started=time.perf_counter()
    with FaceTracker(model) as tracker:
        c=Collector(tracker);e=extract_video(folder/'vid.avi',c,patches=True,sampling='fractional')
    faces,skin=np.array(c.faces),np.array(c.skin)
    arrays=dict(time=e.time,faces=faces,skin=skin)
    for group in ('rgb','pixels','geometry','patch_rgb','patch_pixels'):
        arrays.update({group+'__'+n:a for n,a in getattr(e,group).items()})
    info=dict(identity=identity,metadata=e.metadata,box=c.box.tolist(),
              extraction_wall_seconds=time.perf_counter()-started,decoded_frames=len(e.time))
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache,**arrays);write_json(meta,info)
    return e,faces,skin,info


def detail(result):
    return dict(bpm=result.bpm,peak_fraction=result.peak_fraction,warnings=result.warnings,
                waveform_start_s=float(result.time[0]),waveform_end_s=float(result.time[-1]),
                waveform_samples=len(result.time),rejection_reason=None if result.bpm is not None else 'spectral_rejection')


def unavailable(reason):return dict(bpm=None,rejection_reason=reason)


def require_original_support(row):
    if row['analysis_start_s'] is None or sum(row['usable_regions'].values())<2:
        raise ValueError('Original quality/support exclusions')


def record(folder,output,backend,model,assets,registry):
    e,faces,skin,info=extract(folder,output,model,assets,registry)
    rt,rb=load_reference(folder/'ground_truth.txt')
    original=build_regional_comparison(e,window_policy='continuous')
    # This separate lane intentionally reproduces the noncausal loader's full-
    # video normalization and 4x180-frame batching. It cannot be a live candidate.
    started=time.perf_counter();native=np.cumsum(backend.predict_native(faces))
    native_wall=time.perf_counter()-started
    rows=[];causal_times=[]
    for original_row in original['windows']:
        start,end=original_row['start_s'],original_row['end_s']
        a,b=original_row['analysis_start_s'],original_row['analysis_end_s']
        row=dict(start_s=start,end_s=end,original_analysis_start_s=a,original_analysis_end_s=b,
                 usable_regions=original_row['usable_regions'],
                 nominal_reference_bpm=reference_window(rt,rb,start,end),estimates={})
        indices=np.array([],dtype=int)
        try:
            require_original_support(original_row)
            selected=np.flatnonzero((e.time>=a)&(e.time<=b))
            grid,near=uniform_indices(e.time[selected]);indices=selected[near]
            if not np.isfinite(skin[indices]).all() or (skin[indices]<=0).any():raise ValueError('Unavailable whole-face skin samples')
            row['matched_support']=dict(start_s=float(grid[0]),end_s=float(grid[-1]),samples=len(grid),
                input_indices_sha256=hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest())
            sources={'face_skin_POS':(pulse_source(skin[indices],30.,'pos'),False)}
            t0=time.perf_counter();sources['causal_EfficientPhys']=(backend.predict_window(faces[indices]),True)
            causal_times.append(time.perf_counter()-t0)
            if indices[-1]<len(native):sources['offline_native_EfficientPhys']=(native[indices],False)
            for source,(wave,derivative) in sources.items():
                for profile in PROFILES:
                    row['estimates'][source+'/'+profile]=detail(score_waveform(grid,wave,profile,derivative=derivative))
        except ValueError as exc:
            row['input_failure']=str(exc)
        for key in PRIMARY+NATIVE:
            row['estimates'].setdefault(key,unavailable(row.get('input_failure','Native chunk tail unavailable')))
        # Preserve the original engine on its original support as a separate
        # diagnostic lane; it is not a matched-ROI or matched-filter comparison.
        for key,layout in zip(BASELINES,('three_regions','twelve_patches')):
            decision=original_row['methods']['pos'][layout]['regional_gate']
            row['estimates'][key]=dict(bpm=decision['bpm_candidate'],waveform_start_s=a,waveform_end_s=b,
                rejection_reason=None if decision['bpm_candidate'] is not None else 'original_quality_or_consensus')
        for d in row['estimates'].values():
            ref=reference_window(rt,rb,d.get('waveform_start_s'),d.get('waveform_end_s'))
            d['actual_support_reference_bpm']=ref
            d['error_bpm']=d['bpm']-ref if d['bpm'] is not None and ref is not None and row['nominal_reference_bpm'] is not None else None
        supports={(d['waveform_start_s'],d['waveform_end_s'],d['waveform_samples']) for key,d in row['estimates'].items()
                  if key in PRIMARY+NATIVE and 'waveform_samples' in d}
        if len(supports)>1:raise ValueError('Matched waveform support changed across candidates')
        rows.append(row)
        print(f'{folder.name}: scored window {start:.0f}-{end:.0f}s',flush=True)
    result=dict(recording=folder.name,status='completed',input=info,windows=rows,
        alignment='Shared elapsed origin assumed, offset=0; hardware sync and mirror identity not independently verified',
        native_lane='Full-video normalization and native batches; custom common filtering/scoring, not published Toolbox HR metrics',
        causal_lane='Completed-window normalization and original buffered quality policy; no statistics after selected window',
        observations=dict(native_inference_seconds=native_wall,causal_window_seconds=causal_times,
            scope='Offline replay on this host; not a camera throughput or sample-loss benchmark'))
    write_json(output/'report.json',result)
    return result,faces[0],skin[0]


def metrics(records,key):
    windows=[w for r in records for w in r.get('windows',[])]
    eligible=[w for w in windows if w['nominal_reference_bpm'] is not None]
    errors=[w['estimates'][key]['error_bpm'] for w in eligible if w['estimates'][key]['error_bpm'] is not None]
    return dict(total_windows=len(windows),reference_valid_windows=len(eligible),
        estimated_windows=sum(w['estimates'][key]['bpm'] is not None for w in windows),scorable_windows=len(errors),
        coverage=len(errors)/len(eligible) if eligible else 0.,
        mae_bpm=float(np.mean(np.abs(errors))) if errors else None,
        max_error_bpm=float(np.max(np.abs(errors))) if errors else None,
        rejection_counts=dict(Counter(w['estimates'][key]['rejection_reason'] for w in windows
                                     if w['estimates'][key].get('rejection_reason'))))


def passes(m,targets,each=False):
    threshold=targets['reference_valid_window_coverage_each_recording_minimum' if each else 'reference_valid_window_coverage_overall_minimum']
    if each:return m['coverage']>=threshold
    return (m['coverage']>=threshold and m['mae_bpm'] is not None and m['mae_bpm']<=targets['accepted_mae_bpm_maximum']
            and m['max_error_bpm']<=targets['accepted_absolute_error_bpm_maximum'])


def select(records,registry,gates):
    expected={'subject'+str(n) for n in registry['regression_cohort']}
    complete={r['recording'] for r in records if r['status']=='completed'}
    candidates=[]
    if len(records)!=len(expected) or complete!=expected:return None
    for key in PRIMARY:
        m=metrics(records,key)
        if passes(m,gates['targets']) and all(passes(metrics([r],key),gates['targets'],True) for r in records):
            candidates.append((m['mae_bpm'],-m['coverage'],key))
    return min(candidates)[2] if candidates else None


def controls(backend,first_face,first_skin,model):
    """Image/RGB fixtures with no physiological pulse; not natural-video scores."""
    t=np.arange(360)/30;rows=[]
    base=first_face.astype(float)
    for label,gain in (('flat',np.ones((360,3))),
                       ('periodic_light_75bpm',1+np.sin(2*np.pi*1.25*t[:,None])*np.array([.025,.05,.015]))):
        faces=np.clip(base[None]*gain[:,None,None,:],0,255).astype(np.uint8)
        rgb=first_skin[None]*gain
        waves={'face_skin_POS':(pulse_source(rgb,30.,'pos'),False),
               'causal_EfficientPhys':(backend.predict_window(faces),True)}
        estimates={}
        for source,(wave,derivative) in waves.items():
            for profile in PROFILES:estimates[source+'/'+profile]=detail(score_waveform(t,wave,profile,derivative=derivative))
        rows.append(dict(fixture=label,physiological_pulse=False,estimates=estimates))
    from pulsetrace.sampling import FrameSampler,samples_to_extraction
    blank=np.zeros((480,640,3),np.uint8);sampler=FrameSampler(sampling='fractional',patches=True)
    samples=[]
    with FaceTracker(model) as tracker:
        for at in t:
            points=tracker.detect(blank,float(at))
            if points is not None:raise ValueError('Blank-frame control unexpectedly detected a face')
            samples.append(sampler.sample(blank,points,float(at)))
    missing=build_regional_comparison(samples_to_extraction(samples),window_policy='continuous',window_starts=[0.])['windows'][0]
    try:require_original_support(missing)
    except ValueError:
        rows.append(dict(fixture='no_face',physiological_pulse=False,tracked_blank_frames=len(samples),
            estimates={key:unavailable('Original no-face/quality gate; no pulse-model invocation') for key in PRIMARY}))
    else:raise ValueError('No-face control was not blocked by original quality policy')
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('outputs/recovery-data'))
    p.add_argument('--output',type=Path,default=Path('outputs/recovery-benchmark'))
    p.add_argument('--assets',type=Path,default=Path('models/recovery'))
    p.add_argument('--model',type=Path,default=Path('models/face_landmarker.task'))
    p.add_argument('--registry',type=Path,default=Path('examples/extraction-experiments/recovery-runtime.json'))
    p.add_argument('--gates',type=Path,default=Path('examples/extraction-experiments/recovery-gates.json'))
    args=p.parse_args();registry=json.loads(args.registry.read_text());gates=json.loads(args.gates.read_text())
    # No fresh-cohort mode: selection and control outcomes must first be frozen
    # in version control. A failed regression does not consume the holdout.
    backend=EfficientPhysBackend(args.assets,registry);backend.torch.set_num_threads(2)
    records=[];fixture=None
    for number in registry['regression_cohort']:
        name='subject'+str(number)
        try:
            report,face,skin=record(args.data/name,args.output/name,backend,args.model,args.assets,registry)
            if fixture is None and np.isfinite(skin).all():fixture=(face,skin)
        except (ValueError,OSError,RuntimeError) as exc:
            report=dict(recording=name,status='failed',failure=str(exc),windows=[])
            print(name+': FAILED '+str(exc),flush=True)
        records.append(report)
        write_json(args.output/'progress.json',records)
    negative=controls(backend,*fixture,args.model) if fixture is not None else []
    selected=select(records,registry,gates)
    control_pass=bool(negative) and selected is not None and all(r['estimates'][selected]['bpm'] is None for r in negative)
    common={}
    rows=[w for r in records for w in r['windows']]
    for profile in PROFILES:
        keys=[s+'/'+profile for s in ('face_skin_POS','causal_EfficientPhys')]
        paired=[w for w in rows if all(w['estimates'][key]['error_bpm'] is not None for key in keys)]
        common[profile]=dict(windows=len(paired),mae_bpm={key:float(np.mean([abs(w['estimates'][key]['error_bpm']) for w in paired])) if paired else None for key in keys})
    control_passes={key:bool(negative) and all(r['estimates'][key]['bpm'] is None for r in negative) for key in PRIMARY}
    largest={key:sorted([dict(recording=r['recording'],start_s=w['start_s'],bpm=w['estimates'][key]['bpm'],
        reference_bpm=w['estimates'][key]['actual_support_reference_bpm'],error_bpm=w['estimates'][key]['error_bpm'])
        for r in records for w in r['windows'] if w['estimates'][key]['error_bpm'] is not None],
        key=lambda x:abs(x['error_bpm']),reverse=True)[:5] for key in PRIMARY}
    report=dict(registry_sha256=sha256_file(args.registry),gates_sha256=sha256_file(args.gates),
        code_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in
                     (Path(__file__).resolve(),ROOT/'src/pulsetrace/recovery.py',ROOT/'src/pulsetrace/signal.py')},
        torch=backend.torch.__version__,device='cpu',records=records,
        summary={key:metrics(records,key) for key in PRIMARY+NATIVE+BASELINES},
        per_recording={r['recording']:{key:metrics([r],key) for key in PRIMARY} for r in records},
        common_window_errors=common,largest_accepted_errors=largest,synthetic_controls=negative,
        control_passes=control_passes,regression_selected=selected,
        controls_pass_for_selected=control_pass,fresh_cohort_evaluated=False,
        promotion_status='Requires frozen fresh-cohort evaluation and independent camera reference' if control_pass else 'Blocked; keep live defaults unchanged',
        limitations=['Overlapping windows, small development cohort, device BPM rather than clinical validation',
                     'No live camera latency, sample-loss, or human setup accuracy established',
                     'Native normalization is offline only; primary replay includes existing 0.5s quality lookahead'])
    write_json(args.output/'summary.json',report)
    print(json.dumps(dict(summary=report['summary'],selected=selected,control_pass=control_pass)),flush=True)


if __name__=='__main__':main()
