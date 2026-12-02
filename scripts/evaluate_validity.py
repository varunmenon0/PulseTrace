"""Supplement frozen camera predictions with independent reference/withholding audits."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_recovery_reference import contact_waveform
from benchmark_recovery import write_json
from benchmark_ubfc import sha256_file
from pulsetrace.background import sample_background
from pulsetrace.contact_reference import automatic_reference,contact_segments
from pulsetrace.lighting import build_reference
from pulsetrace.recovery import uniform_indices
from pulsetrace.tracking import FaceTracker
from pulsetrace.validity import image_observation,withhold
from pulsetrace.video import VideoReader


ROOT=Path(__file__).resolve().parents[1]
SOURCES=('face_skin_POS/baseline','causal_EfficientPhys/baseline')
VIEWS=('raw','image_only','background_only','combined')


def collect_background(folder,cache,model,roi,expected_time,identity):
    from pulsetrace import background,tracking,video
    inputs=dict(video_sha256=identity['vid.avi'],landmarker_sha256=sha256_file(model),roi=roi,
        code={p:sha256_file(Path(m.__file__)) for p,m in [('background',background),('tracking',tracking),('video',video)]})
    if inputs['landmarker_sha256']!=identity['landmarker']:raise ValueError('Face tracker asset changed')
    metadata=cache.with_suffix('.json')
    if cache.exists() and metadata.exists() and json.loads(metadata.read_text())['identity']==inputs:
        with np.load(cache,allow_pickle=False) as a:
            if not np.array_equal(a['time'],expected_time):raise ValueError('Background cache timestamps differ')
            return a['rgb'].copy(),json.loads(metadata.read_text())
    if sha256_file(folder/'vid.avi')!=inputs['video_sha256']:raise ValueError('Video identity changed')
    times=[];rgb=[];reasons=[]
    with FaceTracker(model) as tracker,VideoReader(folder/'vid.avi') as reader:
        for frame in reader:
            points=tracker.detect(frame.bgr,frame.time)
            sample=sample_background(frame.bgr,points,roi)
            times.append(frame.time);rgb.append(sample['rgb']);reasons.append(sample['reason'] or 'available')
            if len(times)%500==0:print(f'{folder.name}: background {len(times)} frames',flush=True)
    if not np.array_equal(times,expected_time):raise ValueError('Decoded background/face frame timestamps differ')
    cache.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache,time=np.array(times),rgb=np.array(rgb))
    info=dict(identity=inputs,decoded_frames=len(times),reasons=dict(Counter(reasons)))
    write_json(metadata,info);return np.array(rgb),info


def summarize(rows,source,view,reference='contact'):
    if reference not in ('contact','device'):raise ValueError('Unknown reference policy')
    eligible=[r for r in rows if (r['nominal_contact']['bpm'] if reference=='contact' else r['old_nominal_device_label']) is not None]
    error_key=reference+'_error_bpm'
    errors=[r['estimates'][source][view][error_key] for r in eligible
            if r['estimates'][source][view][error_key] is not None]
    return dict(nominal_windows=len(rows),reference_valid_windows=len(eligible),scorable_windows=len(errors),
        candidate_windows=sum(r['estimates'][source][view]['bpm'] is not None for r in rows),
        coverage=len(errors)/len(eligible) if eligible else 0.,
        mae_bpm=float(np.mean(np.abs(errors))) if errors else None,
        max_error_bpm=float(np.max(np.abs(errors))) if errors else None)


def evaluate(report,args,protocol):
    records=[]
    for old in report['records']:
        name=old['recording'];folder=args.data/name
        path=folder/'ground_truth.txt'
        if sha256_file(path)!=old['input']['identity']['ground_truth.txt']:raise ValueError('Contact reference identity changed')
        rt,wave=contact_waveform(path);segments=contact_segments(rt,wave)
        reference_all=np.loadtxt(path)
        with np.load(args.frames/name/'frames.npz',allow_pickle=False) as a:
            t,faces=a['time'].copy(),a['faces'].copy()
        bg,info=collect_background(folder,args.output/name/'background.npz',args.model,
                                  protocol['withholding_policy']['background_roi_xywh'],t,old['input']['identity'])
        rows=[]
        for row in old['windows']:
            nominal=automatic_reference(segments,row['start_s'],row['end_s'])
            sample=next((d for k,d in row['estimates'].items() if k in SOURCES and 'waveform_samples' in d),None)
            actual=automatic_reference(segments,None if sample is None else sample['waveform_start_s'],
                                       None if sample is None else sample['waveform_end_s'])
            image=dict(status='image_input_unavailable',global_explained_fraction=None)
            background=build_reference([],None)
            if 'matched_support' in row:
                original=np.flatnonzero((t>=row['original_analysis_start_s'])&(t<=row['original_analysis_end_s']))
                grid,near=uniform_indices(t[original]);indices=original[near]
                if hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest()!=row['matched_support']['input_indices_sha256']:
                    raise ValueError('Matched frame indices changed')
                image=image_observation(faces[indices]);background=build_reference(grid,bg[indices])
            estimates={}
            for source in SOURCES:
                d=row['estimates'][source];raw=d['bpm'];screen=withhold(raw,image,background)
                candidates=dict(raw=raw,image_only=raw if image['status']=='image_variation_not_explained' else None,
                                background_only=screen['background']['bpm'],combined=screen['bpm'])
                estimates[source]={view:dict(bpm=bpm,device_error_bpm=d['error_bpm'] if bpm is not None else None,
                    contact_error_bpm=None if bpm is None or nominal['bpm'] is None or actual['bpm'] is None else bpm-actual['bpm'])
                                   for view,bpm in candidates.items()}
                estimates[source]['decision']=screen
            rows.append(dict(recording=name,start_s=row['start_s'],end_s=row['end_s'],
                nominal_contact=nominal,actual_support_contact=actual,
                old_nominal_device_label=row['nominal_reference_bpm'],estimates=estimates))
        same_count=len(rt)==len(t)
        delta=rt-t if same_count else None
        # The equal counts are an observation, not evidence establishing an
        # index-to-index clock mapping. Never remap timestamps to improve HR.
        clock=dict(video_end_s=float(t[-1]),reference_end_s=float(rt[-1]),same_sample_count=same_count,
            indexed_reference_minus_video_s=None if delta is None else np.quantile(delta,[0,.5,1]).tolist(),
            offset_applied_s=0.,clock_mapping_verified=False)
        invalid=int(np.sum((reference_all[1]<40)|(reference_all[1]>200)))
        record=dict(recording=name,status='completed',clock=clock,invalid_device_label_samples=invalid,
                    reference_sha256=old['input']['identity']['ground_truth.txt'],
                    contact_segments=len(segments),background=info,windows=rows)
        records.append(record);write_json(args.output/name/'validity-report.json',record)
        print(name+' '+json.dumps({s:{v:summarize(rows,s,v) for v in ('raw','combined')} for s in SOURCES}),flush=True)
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,default=Path('outputs/recovery-benchmark/summary.json'))
    p.add_argument('--frames',type=Path,default=Path('outputs/recovery-benchmark'))
    p.add_argument('--data',type=Path,default=Path('outputs/recovery-data'))
    p.add_argument('--model',type=Path,default=Path('models/face_landmarker.task'))
    p.add_argument('--protocol',type=Path,default=Path('examples/extraction-experiments/validity-protocol.json'))
    p.add_argument('--output',type=Path,default=Path('outputs/reference-validity'))
    args=p.parse_args();original_hash=sha256_file(args.report);report=json.loads(args.report.read_text())
    protocol=json.loads(args.protocol.read_text())
    expected=['subject'+str(n) for n in protocol['regression_cohort']]
    if [r['recording'] for r in report['records']]!=expected or any(r['status']!='completed' for r in report['records']):
        raise ValueError('Complete original fixed regression cohort required; no recording substitution')
    records=evaluate(report,args,protocol);rows=[w for r in records for w in r['windows']]
    result=dict(protocol_sha256=sha256_file(args.protocol),original_report_sha256=original_hash,
        code_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in
                     [Path(__file__).resolve(),ROOT/'src/pulsetrace/contact_reference.py',ROOT/'src/pulsetrace/validity.py']},
        reference_status='Automatic contact-beat supplemental audit; unreviewed, clock mapping unverified',
        records=records,summary={s:{v:summarize(rows,s,v) for v in VIEWS} for s in SOURCES},
        per_recording={r['recording']:{s:{v:summarize(r['windows'],s,v) for v in VIEWS} for s in SOURCES} for r in records},
        device_label_summary={s:{v:summarize(rows,s,v,'device') for v in VIEWS} for s in SOURCES},
        reference_rejections=dict(Counter(r['nominal_contact']['warning'] for r in rows if r['nominal_contact']['bpm'] is None)),
        image_observations=dict(Counter(r['estimates'][SOURCES[0]]['decision']['image']['status'] for r in rows)),
        original_device_label_results=report['summary'],original_device_label_promotion=report['promotion_status'],
        fresh_cohort_evaluated=False,promotion='Blocked: automatic labels are not independently reviewed and clock mapping remains unverified')
    for source in SOURCES:
        lost=[r for r in rows if r['estimates'][source]['raw']['contact_error_bpm'] is not None
              and r['estimates'][source]['combined']['bpm'] is None]
        result['summary'][source]['withheld_scorable_windows']=len(lost)
        result['summary'][source]['withheld_within_5_bpm']=sum(abs(r['estimates'][source]['raw']['contact_error_bpm'])<=5 for r in lost)
    result['reference_comparison']={}
    for source in SOURCES:
        common=[r['estimates'][source]['raw'] for r in rows if all(r['estimates'][source]['raw'][p+'_error_bpm'] is not None for p in ('contact','device'))]
        result['reference_comparison'][source]=dict(common_windows=len(common),
            **{p+'_mae_bpm':float(np.mean([abs(d[p+'_error_bpm']) for d in common])) if common else None for p in ('contact','device')})
    if sha256_file(args.report)!=original_hash:raise ValueError('Original report changed')
    write_json(args.output/'summary.json',result)
    print(json.dumps(dict(summary=result['summary'],reference_rejections=result['reference_rejections'])),flush=True)


if __name__=='__main__':main()
