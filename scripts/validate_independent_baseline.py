"""Offline same-frame baseline diagnosis; never changes the live estimator."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from types import MethodType,SimpleNamespace

import cv2
import numpy as np
from scipy import signal,sparse

from audit_recovery_reference import contact_waveform
from audit_stream_session import canonical_windows
from benchmark_ubfc import sha256_file
from pulsetrace.agreement import method_agreement
from pulsetrace.contact_reference import automatic_reference,contact_segments
from pulsetrace.live import configuration,event_log,replay_samples,verify_batch
from pulsetrace.recovery import crop_face,first_face_box
from pulsetrace.reference_sources import pos_reference_source
from pulsetrace.sample_archive import SampleReader,SampleWriter
from pulsetrace.sampling import FrameSampler
from pulsetrace.signal import analyze
from pulsetrace.streaming import PulseStream
from pulsetrace.tracking import FaceTracker
from pulsetrace.video import VideoReader
from verify_reference_sources import NumpyCompatibility,load_functions

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'examples/extraction-experiments/independent-baseline-protocol.json'
LANES=('current_face_pos','independent_face_pos','independent_fixed_crop_pos')


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def checked_blob(path,expected):
    raw=path.read_bytes()
    digest=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    if digest!=expected:raise ValueError('Pinned upstream file differs: '+str(path))
    return digest


class IndependentPOS:
    def __init__(self,folder):
        utils=dict(np=NumpyCompatibility(),sparse=sparse)
        load_functions(folder/'utils.py',('detrend',),utils)
        def observed_detrend(data,strength):
            self.raw=np.asarray(data).ravel().copy()
            return utils['detrend'](data,strength)
        self.namespace=dict(np=NumpyCompatibility(),math=math,signal=signal,
            utils=SimpleNamespace(detrend=observed_detrend))
        load_functions(folder/'POS_WANG.py',('_process_video','POS_WANG'),self.namespace)
        self.differences=[]

    def source(self,rgb,fs):
        # One-pixel frames carry exactly the shared ROI mean into the original
        # upstream frame-averaging function. No upstream package initializer runs.
        self.raw=None
        self.namespace['POS_WANG'](rgb[:,None,None,:],fs)
        if self.raw is None or not np.isfinite(self.raw).all():
            raise ValueError('Independent POS source is nonfinite')
        local=pos_reference_source(rgb,fs)
        np.testing.assert_allclose(self.raw,local,rtol=1e-7,atol=1e-10)
        self.differences.append(float(np.max(abs(self.raw-local))))
        return self.raw.copy()


def upstream_cropper(loader,cascade,expected):
    checked_blob(loader,expected)
    class RelocatedCV2:
        def __getattr__(self,name):return getattr(cv2,name)
        def CascadeClassifier(self,path):
            if path!='./dataset/haarcascade_frontalface_default.xml':raise ValueError('Unexpected cascade path')
            return cv2.CascadeClassifier(str(cascade))
    tree=ast.parse(loader.read_bytes())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BaseLoader')
    names={'face_detection','crop_face_resize'}
    nodes=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes}!=names:raise ValueError('Missing pinned crop methods')
    namespace=dict(np=np,cv2=RelocatedCV2(),ceil=math.ceil)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(loader),'exec'),namespace)
    obj=SimpleNamespace()
    for name in names:setattr(obj,name,MethodType(namespace[name],obj))
    return obj


def collect(folder,output,model,cascade,cropper,*,reader_factory=None,allow_crop_failure=False):
    engine=PulseStream(primary_source='face-skin',comparison_diagnostics=False,agreement_policy='flag',step_seconds=2.)
    sampler=FrameSampler(patches=False,face_skin_diagnostic=True)
    meta=dict(mode='independent_baseline_validation',configuration=configuration(engine),
        face_skin_diagnostic=dict(method='pos',mask_version=1,use='primary'),patch_measurements=False,
        frames_saved=False,synthetic=False)
    samples=[];readings=[];groups={};crops=[];first_frames=[];first_crops=[];box=None;crop_error=None
    frame_digest=hashlib.sha256()
    reader_factory=reader_factory or VideoReader
    with event_log(output,meta) as emit,SampleWriter(output/'samples.jsonl',meta) as archive, \
            reader_factory(folder/'vid.avi') as reader,FaceTracker(model) as tracker:
        for frame in reader:
            rgb=cv2.cvtColor(frame.bgr,cv2.COLOR_BGR2RGB)
            if box is None and crop_error is None:
                # Disclose and reject the native loader's ambiguous/full-frame
                # fallbacks; never substitute a different recording.
                try:box=first_face_box(rgb,cv2.CascadeClassifier(str(cascade)))
                except ValueError as exc:
                    if not allow_crop_failure:raise
                    crop_error=str(exc)
            crop=None if box is None else crop_face(rgb,box)
            if crop is not None and len(first_frames)<20:first_frames.append(rgb.copy());first_crops.append(crop.copy())
            crops.append(np.full(3,np.nan) if crop is None else crop.mean(axis=(0,1)))
            frame_digest.update(frame.index.to_bytes(8,'little'));frame_digest.update(frame.bgr.tobytes())
            sample=sampler.sample(frame.bgr,tracker.detect(frame.bgr,frame.time),frame.time)
            samples.append(sample);archive.write(sample)
            new=engine.push(sample);readings.extend(new);groups.setdefault(engine.session,[]).append(sample)
            for row in new:emit(row.to_dict())
            if len(samples)%400==0:print(f'Decoded and sampled {len(samples)} shared frames',flush=True)
        audit=verify_batch(groups,readings,engine)
        summary=dict(finalized_windows=engine.finalized_windows,estimated_windows=engine.estimated_windows-engine.uncertain_windows,
            raw_estimated_windows=engine.estimated_windows,uncertain_windows=engine.uncertain_windows,
            samples=len(samples),resets=engine.resets,batch_parity=audit,timestamp_fallbacks=reader.timestamp_fallbacks,
            incomplete_tail='No EOF flush or fabricated future samples')
        emit(dict(type='summary',**summary))
    write(output/'stream-summary.json',summary)
    native=None
    if first_frames:
        native=cropper.crop_face_resize(np.asarray(first_frames),True,'HC',True,1.5,False,30,False,72,72)
        np.testing.assert_array_equal(native,np.asarray(first_crops))
    np.savez_compressed(output/'fixed-crop-means.npz',time=np.array([s.time for s in samples]),rgb=np.array(crops))
    return samples,[r.to_dict() for r in readings],np.array(crops),dict(**summary,
        first_face_box=None if box is None else box.tolist(),crop_error=crop_error,crop_parity_frames=len(first_frames),
        crop_max_difference=None if native is None else float(np.max(abs(native-np.asarray(first_crops)))),
        decoded_frames_sha256=frame_digest.hexdigest())


def detail(result):
    return dict(bpm=result.bpm,peak_fraction=result.peak_fraction,
        analysis_start_s=float(result.time[0]),analysis_end_s=float(result.time[-1]),samples=len(result.time))


def outcome(times,rgb,independent=None):
    if not np.isfinite(rgb).all() or (rgb<=0).any():
        return dict(status='unavailable',bpm=None,raw_bpm=None,reason='missing_selected_samples')
    try:
        pos=analyze(times,rgb,method='pos',min_seconds=10.,_source=None if independent is None else independent.source)
        green=analyze(times,rgb,method='green',min_seconds=10.)
    except ValueError as exc:
        return dict(status='unavailable',bpm=None,raw_bpm=None,reason='analysis_unavailable',detail=str(exc))
    check=method_agreement(green.bpm,pos.bpm)
    status='unavailable' if pos.bpm is None else 'uncertain' if check['status']=='method_disagreement' else 'estimate'
    return dict(status=status,bpm=pos.bpm if status=='estimate' else None,raw_bpm=pos.bpm,
        reason='spectral_rejection' if pos.bpm is None else 'method_disagreement' if status=='uncertain' else None,
        pos=detail(pos),green=detail(green))


def compare(samples,windows,independent,*,crop_rgb=None,segments=None,reference_provider=None):
    times=np.array([s.time for s in samples]);skin=np.array([s.face_skin['rgb'] for s in samples]);rows=[]
    if crop_rgb is not None and np.shape(crop_rgb)!=(len(samples),3):
        raise ValueError('Fixed-crop measurements must match every original frame')
    if segments is not None and reference_provider is not None:raise ValueError('Choose one explicit reference source')
    reference=reference_provider
    if segments is not None:reference=lambda start,end:automatic_reference(segments,start,end)
    for window in windows:
        q=window['quality'];start,end=window['start_s'],window['end_s']
        a,b=q.get('selected_support_start_s'),q.get('selected_support_end_s')
        # Eligibility and contact rates are computed before invoking any source.
        nominal=None if reference is None else reference(start,end)
        selected=(times>=a)&(times<=b) if a is not None and b is not None else np.zeros(len(times),bool)
        support=None
        if np.any(selected):
            from pulsetrace.signal import prepare_series
            grid,_,fs,_,_=prepare_series(times[selected],np.ones((int(selected.sum()),3)),min_seconds=10.)
            support=dict(start_s=float(grid[0]),end_s=float(grid[-1]),samples=len(grid),sample_rate=fs)
        actual=None if reference is None or support is None else reference(support['start_s'],support['end_s'])
        row=dict(start_s=start,end_s=end,session=window['session'],support=support,
            selected_indices_sha256=hashlib.sha256(np.flatnonzero(selected).astype('<i8').tobytes()).hexdigest(),
            nominal_reference=nominal,actual_reference=actual,outcomes={})
        usable=support is not None and sum(q['usable_regions_on_selected_support'].values())>=2
        for name in LANES if crop_rgb is not None else LANES[:2]:
            result=dict(status='unavailable',bpm=None,raw_bpm=None,reason='original_quality_exclusions')
            if usable:
                rgb=skin if name!='independent_fixed_crop_pos' else crop_rgb
                result=outcome(times[selected],rgb[selected],None if name=='current_face_pos' else independent)
                if 'pos' in result:
                    assert result['pos']['analysis_start_s']==support['start_s'] and result['pos']['analysis_end_s']==support['end_s']
                    assert result['pos']['samples']==support['samples']
            valid=nominal is not None and nominal['bpm'] is not None and actual is not None and actual['bpm'] is not None
            result['error_bpm']=result['bpm']-actual['bpm'] if valid and result['bpm'] is not None else None
            row['outcomes'][name]=result
        current=row['outcomes']['current_face_pos']
        if current['status']!=window['status'] or current['bpm']!=window['bpm']:
            raise ValueError('Current live decision did not reproduce exactly')
        if 'pos' in current:
            if current['raw_bpm']!=q['face_skin_pos']['bpm'] or current['pos']['peak_fraction']!=q['face_skin_pos']['peak_fraction']:
                raise ValueError('Current POS spectrum did not reproduce exactly')
        rows.append(row)
    return rows


def metrics(rows):
    names=tuple(rows[0]['outcomes']) if rows else ()
    eligible=[r for r in rows if r['nominal_reference'] is not None and r['nominal_reference']['bpm'] is not None]
    result={}
    for name in names:
        accepted=[r['outcomes'][name]['bpm'] for r in rows if r['outcomes'][name]['bpm'] is not None]
        errors=[r['outcomes'][name]['error_bpm'] for r in eligible if r['outcomes'][name]['error_bpm'] is not None]
        result[name]=dict(status_counts=dict(Counter(r['outcomes'][name]['status'] for r in rows)),
            returned_range=[min(accepted),max(accepted)] if accepted else None,
            nominal_reference_valid_windows=len(eligible),scorable_windows=len(errors),
            coverage=len(errors)/len(eligible) if eligible else None,
            mae_bpm=float(np.mean(np.abs(errors))) if errors else None,max_error_bpm=float(np.max(np.abs(errors))) if errors else None)
    common=[r for r in eligible if all(r['outcomes'][n]['error_bpm'] is not None for n in names)]
    return dict(lanes=result,common_windows=len(common),
        common_mae_bpm={n:float(np.mean([abs(r['outcomes'][n]['error_bpm']) for r in common])) if common else None for n in names})


def run(data,upstream,model,assets,output,personal=None):
    spec=json.loads(PROTOCOL.read_text())
    if output.exists():raise ValueError('Choose a new validation output folder')
    manifest=json.loads((ROOT/spec['recording_manifest']).read_text())
    for name,identity in manifest['files'].items():
        path=data/name
        if path.stat().st_size!=identity['bytes'] or sha256_file(path)!=identity['sha256']:
            raise ValueError('Public recording identity differs: '+name)
    registry=json.loads((ROOT/'examples/extraction-experiments/recovery-runtime.json').read_text())
    for name in ('BaseLoader.py','haarcascade_frontalface_default.xml'):
        if sha256_file(assets/name)!=registry['assets'][name]['sha256']:raise ValueError('Crop asset differs: '+name)
    checked_blob(upstream/'UBFC-rPPG_UNSUPERVISED.yaml',spec['upstream_git_blobs']['UBFC-rPPG_UNSUPERVISED.yaml'])
    independent=IndependentPOS(upstream)
    cropper=upstream_cropper(assets/'BaseLoader.py',assets/'haarcascade_frontalface_default.xml',spec['upstream_git_blobs']['BaseLoader.py'])
    rt,wave=contact_waveform(data/'ground_truth.txt');segments=contact_segments(rt,wave)
    samples,windows,crops,capture=collect(data,output/'capture',model,assets/'haarcascade_frontalface_default.xml',cropper)
    rows=compare(samples,windows,independent,crop_rgb=crops,segments=segments)
    original_contact=np.loadtxt(data/'ground_truth.txt')
    video_times=np.array([s.time for s in samples])
    clock_difference=(video_times-original_contact[2]) if len(video_times)==original_contact.shape[1] else None
    report=dict(type='independent_baseline_validation',protocol=spec,protocol_sha256=sha256_file(PROTOCOL),
        public_input=manifest,capture=capture,metrics=metrics(rows),windows=rows,
        contact=dict(segments=len(segments),reference_offset_s=0.,reference_samples=len(rt),
            raw_reference_samples=original_contact.shape[1],
            index_clock_max_abs_difference_s=float(np.max(abs(clock_difference))) if clock_difference is not None else None,
            method='Frozen contact-only automatic beat rate with nominal eligibility; not reviewed beat annotations'),
        upstream_source_parity=dict(source_calls=len(independent.differences),max_abs_difference=max(independent.differences,default=None)),
        identity=dict(model_sha256=sha256_file(model),script_sha256=sha256_file(Path(__file__)),
            samples_sha256=sha256_file(output/'capture/samples.jsonl'),fixed_crop_means_sha256=sha256_file(output/'capture/fixed-crop-means.npz'),
            source_sha256={n:sha256_file(ROOT/'src/pulsetrace'/n) for n in ('signal.py','streaming.py','face_skin.py','sampling.py','contact_reference.py','reference_sources.py')}),
        limitation='One previously evaluated public recording; no native full-Toolbox accuracy reproduction, camera test, clinical validity, verified clock mapping or source promotion.')
    if personal is not None:
        replay_samples(personal,output/'personal-replay',verify=True)
        with SampleReader(personal) as reader:original=list(reader)
        def load(path):return [r for line in path.read_text().splitlines() if (r:=json.loads(line))['type']=='window']
        before=load(personal.with_name('stream.jsonl'));after=load(output/'personal-replay/stream.jsonl')
        if canonical_windows(before)!=canonical_windows(after):raise ValueError('Personal archive replay differs')
        n=len(independent.differences);personal_rows=compare(original,before,independent)
        report['personal']=dict(samples_sha256=sha256_file(personal),baseline_reproduced=True,metrics=metrics(personal_rows),windows=personal_rows,
            source_parity_max_abs_difference=max(independent.differences[n:],default=None),
            scope='Archived RGB only, no synchronized contact reference or raw frames; no accuracy score or fixed-crop reconstruction')
    write(output/'comparison.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--upstream',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=Path('models/face_landmarker.task'))
    parser.add_argument('--assets',type=Path,default=Path('models/recovery'))
    parser.add_argument('--samples',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=run(args.data,args.upstream,args.model,args.assets,args.output,args.samples)
    print(json.dumps(dict(public=result['metrics'],personal=result.get('personal',{}).get('metrics')),indent=2))
