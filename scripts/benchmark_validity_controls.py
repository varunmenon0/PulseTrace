"""Frozen quantized image/RGB controls; kept separate from natural-video scores."""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

from benchmark_recovery import write_json
from benchmark_ubfc import sha256_file
from pulsetrace.lighting import build_reference
from pulsetrace.recovery import EfficientPhysBackend,score_waveform
from pulsetrace.signal import pulse_source
from pulsetrace.validity import guarded_estimate,image_observation,withhold


def conditions(protocol):
    seeds=protocol['synthetic_controls']['seeds'];rates=protocol['synthetic_controls']['pulse_bpm']
    lights=protocol['synthetic_controls']['light_bpm'];amps=protocol['synthetic_controls']['relative_light_amplitudes']
    yield dict(case='static',pulse_bpm=None,light_bpm=None,amplitude=0.,seed=seeds[0])
    for seed in seeds:yield dict(case='noise_only',pulse_bpm=None,light_bpm=None,amplitude=0.,seed=seed)
    for case in ('pulse_only','missing_background','pulse_contaminated_background'):
        for bpm,seed in product(rates,seeds):yield dict(case=case,pulse_bpm=bpm,light_bpm=None,amplitude=0.,seed=seed)
    for case in ('global_light_only','localized_light_only'):
        for light,amp,seed in product(lights,amps,seeds):yield dict(case=case,pulse_bpm=None,light_bpm=light,amplitude=amp,seed=seed)
    for bpm,light,amp,seed in product(rates,lights,amps,seeds):
        yield dict(case='pulse_and_shared_light',pulse_bpm=bpm,light_bpm=light,amplitude=amp,seed=seed)
    for bpm,amp,seed in product(rates,amps,seeds):
        yield dict(case='pulse_light_same_frequency',pulse_bpm=bpm,light_bpm=bpm,amplitude=amp,seed=seed)


def fixture(base,condition,spec,protocol):
    t=np.arange(round(protocol['seconds']*protocol['fps']))/protocol['fps']
    yy,xx=np.mgrid[:72,:72];cx,cy=spec['skin_ellipse']['center'];rx,ry=spec['skin_ellipse']['radii']
    mask=((xx-cx)/rx)**2+((yy-cy)/ry)**2<=1
    rng=np.random.default_rng(condition['seed']);x=np.broadcast_to(base,(len(t),72,72,3)).astype(float).copy()
    bg=np.tile(spec['background_base_rgb'],(len(t),1)).astype(float)
    if condition['pulse_bpm'] is not None:
        pulse=np.sin(2*np.pi*condition['pulse_bpm']/60*t)
        x*=1+pulse[:,None,None,None]*mask[None,:,:,None]*np.array(spec['relative_pulse_rgb'])
        x+=rng.normal(size=x.shape)*base[None]*spec['relative_noise_std']
    elif condition['case']=='noise_only':x+=rng.normal(size=x.shape)*base[None]*spec['relative_noise_std']
    if condition['light_bpm'] is not None:
        wave=np.sin(2*np.pi*condition['light_bpm']/60*t)
        local=mask if condition['case']=='localized_light_only' else np.ones_like(mask)
        x*=1+condition['amplitude']*wave[:,None,None,None]*local[None,:,:,None]*np.array(spec['light_channel_multipliers'])
        if condition['case']!='localized_light_only':
            bg*=1+condition['amplitude']*wave[:,None]*np.array(spec['background_shared_light_rgb'])
    if condition['case']=='pulse_contaminated_background':bg*=1+pulse[:,None]*np.array(spec['relative_pulse_rgb'])
    frames=np.clip(np.rint(x),0,255).astype(np.uint8)
    rgb=frames[:,mask].mean(axis=1)
    # A small independent non-skin patch. Quantization occurs before averaging.
    pixels=bg[:,None,:]+rng.normal(size=(len(t),100,3))*bg[:,None,:]*spec['relative_noise_std']
    background=np.clip(np.rint(pixels),0,255).astype(np.uint8).mean(axis=1)
    if condition['case']=='missing_background':background=None
    return t,frames,rgb,background


def summarize(rows,source,view):
    pulse=[r for r in rows if r['condition']['pulse_bpm'] is not None]
    negative=[r for r in rows if r['condition']['pulse_bpm'] is None]
    errors=[r['methods'][source][view]-r['condition']['pulse_bpm'] for r in pulse if r['methods'][source][view] is not None]
    return dict(pulse_present_cases=len(pulse),accepted_pulse_present=len(errors),
        correct_within_5_bpm=sum(abs(e)<=5 for e in errors),wrong_over_5_bpm=sum(abs(e)>5 for e in errors),
        accepted_mae_bpm=float(np.mean(np.abs(errors))) if errors else None,
        no_pulse_cases=len(negative),false_no_pulse_candidates=sum(r['methods'][source][view] is not None for r in negative),
        correct_readings_withheld=sum(r['methods'][source]['raw'] is not None and abs(r['methods'][source]['raw']-r['condition']['pulse_bpm'])<=5
                                     and r['methods'][source][view] is None for r in pulse))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=Path('examples/extraction-experiments/validity-protocol.json'))
    p.add_argument('--fixtures',type=Path,default=Path('examples/extraction-experiments/validity-fixtures.json'))
    p.add_argument('--base',type=Path,default=Path('outputs/recovery-benchmark/subject20/frames.npz'))
    p.add_argument('--assets',type=Path,default=Path('models/recovery'))
    p.add_argument('--model-registry',type=Path,default=Path('examples/extraction-experiments/recovery-runtime.json'))
    p.add_argument('--neural',action='store_true')
    p.add_argument('--output',type=Path,default=Path('outputs/validity-controls'))
    args=p.parse_args();protocol=json.loads(args.protocol.read_text());spec=json.loads(args.fixtures.read_text())
    with np.load(args.base,allow_pickle=False) as a:base=a['faces'][0].copy()
    if hashlib.sha256(base.tobytes()).hexdigest()!=spec['base_crop_sha256']:raise ValueError('Control base image differs')
    backend=EfficientPhysBackend(args.assets,json.loads(args.model_registry.read_text())) if args.neural else None
    if backend:backend.torch.set_num_threads(2)
    rows=[];integration=None
    for i,condition in enumerate(conditions(protocol)):
        t,frames,rgb,bg=fixture(base,condition,spec,protocol['synthetic_controls'])
        image=image_observation(frames);reference=build_reference(t,bg)
        waves={'pos':(pulse_source(rgb,30.,'pos'),False)}
        if backend:waves['efficientphys']=(backend.predict_window(frames),True)
        methods={}
        for name,(wave,derivative) in waves.items():
            raw=score_waveform(t,wave,derivative=derivative).bpm
            result=withhold(raw,image,reference)
            methods[name]=dict(raw=raw,image_only=raw if image['status']=='image_variation_not_explained' else None,
                               background_only=result['background']['bpm'],combined=result['bpm'],decision=result)
        digest=hashlib.sha256(frames.tobytes()+rgb.tobytes()+ (b'missing' if bg is None else bg.tobytes())).hexdigest()
        rows.append(dict(condition=condition,input_sha256=digest,methods=methods))
        if backend and integration is None and condition['case']=='pulse_only':
            direct=guarded_estimate(t,frames,rgb,bg,quality_eligible=True,source='efficientphys',backend=backend)
            if direct['bpm']!=methods['efficientphys']['combined']:raise ValueError('Protected inference differs from paired raw/withheld evaluation')
            integration=dict(condition=condition,same_candidate=True,inference_performed=direct.get('inference_performed',False))
        if i%10==0:print(f'controls: {i+1} cases',flush=True)
    sources=tuple(rows[0]['methods']);views=('raw','image_only','background_only','combined')
    # The same physical pixel sequence admits both interpretations. No label
    # enters the guard, and no detector can assign different results to it.
    alias=next(r for r in rows if r['condition']['case']=='pulse_only')
    pairs=[dict(interpretation=label,input_sha256=alias['input_sha256'],methods=alias['methods'])
           for label in ('physiological_pulse','identical_localized_light_no_pulse')]
    report=dict(synthetic=True,fixture_level='Quantized image crops and paired averaged RGB, not natural video or clinical validation',
        protocol_sha256=sha256_file(args.protocol),fixture_spec_sha256=sha256_file(args.fixtures),
        code_sha256=sha256_file(Path(__file__)),neural=args.neural,protected_inference_check=integration,
        module_sha256={name:sha256_file(Path(__file__).resolve().parents[1]/'src/pulsetrace'/name)
                       for name in ('validity.py','recovery.py','signal.py','lighting.py')},
        model_registry_sha256=sha256_file(args.model_registry) if args.neural else None,
        torch_version=backend.torch.__version__ if backend else None,
        summary={s:{v:summarize(rows,s,v) for v in views} for s in sources},
        by_case={case:{s:{v:summarize([r for r in rows if r['condition']['case']==case],s,v) for v in views} for s in sources}
                 for case in sorted({r['condition']['case'] for r in rows})},
        image_status_counts=dict(Counter(r['methods'][sources[0]]['decision']['image']['status'] for r in rows)),
        non_identifiability_pair=pairs,cases=rows,
        promotion='Blocked whenever any pulse-absent control survives; passing screens never proves pulse')
    write_json(args.output/'summary.json',report);print(json.dumps(report['summary']),flush=True)


if __name__=='__main__':main()
