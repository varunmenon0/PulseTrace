"""Guide three local flashlight recordings and compare their saved diagnostics."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from summarize_tracking import run as tracking_audit
from pulsetrace.sample_archive import SampleReader

PROTOCOL=Path(__file__).parents[1]/'examples/lighting-comparison/protocol.json'
CONDITIONS=(('a1','off'),('b','on'),('a2','off'))


def lighting_audit(source,events,output):
    from audit_lighting_session import run
    return run(source,events,output)


def save_manifest(root,manifest):
    temporary=root/'comparison.tmp'
    temporary.write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    temporary.replace(root/'comparison.json')


def capture_session(model,output,camera):
    from pulsetrace.tracking import FaceTracker
    from pulsetrace.live import webcam
    settings=json.loads(PROTOCOL.read_text())['capture']
    with FaceTracker(model) as tracker:
        return webcam(tracker,output,device=camera,seconds=60,preview=True,
            capture_size=tuple(settings['size']),primary_source=settings['primary_source'],
            method=settings['method'],consensus=settings['consensus'],sampling=settings['sampling'],
            window_policy=settings['window_policy'],agreement_policy=settings['agreement_policy'],
            min_peak_fraction=settings['min_peak_fraction'],background_roi=settings['background_roi'],
            tracking_diagnostics=settings['tracking_diagnostics'])


def record(model,root,*,camera=0,ask=input,capture=capture_session):
    model,root=Path(model),Path(root)
    if not model.is_file():raise ValueError('Face model not found: '+str(model))
    if camera<0:raise ValueError('Camera index must be nonnegative')
    raw=PROTOCOL.read_bytes();protocol=json.loads(raw)
    if (protocol.get('version')!=1 or protocol.get('seconds_per_condition')!=60 or
        [(r['id'],r['flashlight']) for r in protocol['conditions']]!=list(CONDITIONS)):
        raise ValueError('Unexpected lighting comparison protocol')
    root.mkdir(parents=True,exist_ok=False)
    model_hash=hashlib.sha256(model.read_bytes()).hexdigest()
    manifest=dict(version=1,status='preparing',created_utc=datetime.now(timezone.utc).isoformat(),
        protocol=protocol,protocol_sha256=hashlib.sha256(raw).hexdigest(),model_sha256=model_hash,camera=camera,
        recorder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        conditions=[dict(id=name,flashlight=state,status='pending') for name,state in CONDITIONS])
    save_manifest(root,manifest)
    try:
        print('Three 60-second runs: flashlight OFF, ON, then OFF again. No video is saved.')
        print('Keep the camera, screen brightness, room lights and your position fixed.')
        print('Keep the top-left background box away from your face and screens.')
        print('Keep the flashlight fixed; use a steady beam during the middle run.')
        manifest['flashlight_placement']=ask('Where will the flashlight be aimed or bounced? ').strip() or 'Not reported'
        for condition in manifest['conditions']:
            name,state=condition['id'],condition['flashlight']
            ask(f'\nSet the flashlight {state.upper()} for {name.upper()}. Press Enter when ready: ')
            if hashlib.sha256(model.read_bytes()).hexdigest()!=model_hash:
                raise ValueError('Face model changed between conditions')
            if PROTOCOL.read_bytes()!=raw:raise ValueError('Comparison protocol changed between conditions')
            condition['status']='recording';manifest['status']='recording';save_manifest(root,manifest)
            summary=capture(model,root/name,camera)
            with SampleReader(root/name/'samples.jsonl') as reader:times=[s.time for s in reader]
            if summary.get('interrupted') or not times or times[-1]<59.:
                condition['status']='incomplete'
                raise ValueError('Recording stopped early; originals are saved. Start a fresh comparison in a new folder.')
            condition['status']='complete'
            condition['sample_archive_sha256']=hashlib.sha256((root/name/'samples.jsonl').read_bytes()).hexdigest()
            save_manifest(root,manifest)
            while True:
                answer=ask('Manual average BPM during that run, if measured (Enter to skip): ').strip()
                if not answer:condition['manual_average_bpm']=None;break
                try:value=float(answer)
                except ValueError:value=float('nan')
                if np.isfinite(value) and value>0:condition['manual_average_bpm']=value;break
                print('Enter a positive BPM number, or press Enter to skip.')
            save_manifest(root,manifest)
        manifest['status']='recorded';save_manifest(root,manifest)
    except (Exception,KeyboardInterrupt) as exc:
        manifest['status']='interrupted' if isinstance(exc,(KeyboardInterrupt,EOFError)) else 'failed'
        manifest['error']=str(exc) or type(exc).__name__;save_manifest(root,manifest)
        raise
    return manifest


def comparable_settings(header,summary):
    meta=header['metadata']
    return dict(configuration=meta.get('configuration'),sampling=meta.get('sampling'),
        requested_size=meta.get('capture_resolution',{}).get('requested'),
        delivered_shape=summary.get('capture_timing',{}).get('latest_frame_shape'),
        processing_shape=summary.get('capture_timing',{}).get('latest_processing_frame_shape'),
        background=meta.get('background_reference'),tracking=meta.get('tracking_diagnostics'),
        face_skin=meta.get('face_skin_diagnostic'),provenance=header.get('provenance'),synthetic=meta.get('synthetic',False))


def compare(root,*,output=None,lighting=lighting_audit,tracking=tracking_audit):
    root=Path(root);output=Path(output) if output is not None else root/'analysis'
    manifest=json.loads((root/'comparison.json').read_text())
    if (manifest.get('status') not in ('recorded','complete') or
        [(r.get('id'),r.get('flashlight'),r.get('status')) for r in manifest.get('conditions',[])]!=
            [(name,state,'complete') for name,state in CONDITIONS]):
        raise ValueError('All three new recordings must be complete before comparison')
    sessions=[]
    if len({r['sample_archive_sha256'] for r in manifest['conditions']})!=len(CONDITIONS):
        raise ValueError('Each condition needs a distinct new recording; duplicate archives found')
    for condition in manifest['conditions']:
        folder=root/condition['id'];source=folder/'samples.jsonl'
        if hashlib.sha256(source.read_bytes()).hexdigest()!=condition['sample_archive_sha256']:
            raise ValueError('A recorded sample archive changed after capture')
        with SampleReader(source) as reader:header=reader.header
        summary=json.loads((folder/'stream-summary.json').read_text())
        sessions.append((condition,folder,summary,comparable_settings(header,summary)))
    if any(settings!=sessions[0][3] for _,_,_,settings in sessions[1:]):
        raise ValueError('Algorithm, code, dimensions or diagnostic settings differ between conditions; no comparison made')
    settings=sessions[0][3];expected=manifest['protocol']['capture']
    config=settings['configuration'] or {}
    expected_timing=dict(window_seconds=12.,step_seconds=6.,lookahead_seconds=.5,max_gap_seconds=.25)
    if (any(config.get(k)!=expected[k] for k in ('primary_source','method','consensus','window_policy','agreement_policy')) or
        config.get('min_peak_fraction',.35)!=expected['min_peak_fraction'] or
        any(config.get(k)!=v for k,v in expected_timing.items()) or settings['sampling']!=expected['sampling'] or
        settings['requested_size']!=expected['size'] or settings['delivered_shape'] is None or
        settings['processing_shape'] is None or not settings['background'] or not settings['tracking'] or
        settings['background'].get('roi')!=expected['background_roi']):
        raise ValueError('Comparison requires larger-face main mode and all planned capture diagnostics')
    if output.resolve()==root.resolve() or any(output.resolve()==folder.resolve() for _,folder,_,_ in sessions):
        raise ValueError('Use a separate analysis folder')
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for condition,folder,summary,_ in sessions:
        light=lighting(folder/'samples.jsonl',folder/'stream.jsonl',output/condition['id']/'lighting')
        track=tracking(folder/'tracking.jsonl',output/condition['id']/'tracking')
        windows=[w for line in (folder/'stream.jsonl').open() if (w:=json.loads(line)).get('type')=='window']
        values=[w['bpm'] for w in windows if w['bpm'] is not None]
        if len(windows)!=summary['finalized_windows']:raise ValueError('Window log and summary counts differ')
        rows.append(dict(id=condition['id'],flashlight=condition['flashlight'],
            manual_average_bpm=condition.get('manual_average_bpm'),finalized_windows=len(windows),
            resets=summary.get('resets'),saved_samples=summary.get('saved_samples'),
            status_counts=dict(Counter(w['status'] for w in windows)),mean_displayed_bpm=float(np.mean(values)) if values else None,
            range_displayed_bpm=[min(values),max(values)] if values else None,
            displayed_method_agreement=dict(Counter(w['quality'].get('method_agreement',{}).get('status','off') for w in windows if w['bpm'] is not None)),
            background_observations=light['window_status_counts'],capture_timing=summary['capture_timing'],
            tracking_observed_pairs={n:v['observed_pairs'] for n,v in track['regions'].items()},
            face_replay_identical=light['face_replay_identical'],
            sample_archive_sha256=condition['sample_archive_sha256']))
    result=dict(type='flashlight_off_on_off_comparison',conditions=rows,settings=settings,
        protocol_sha256=manifest['protocol_sha256'],flashlight_placement=manifest['flashlight_placement'],
        reference='Manual averages are descriptive; no per-window accuracy scores or fitted parameters',
        interpretation='Separate acquisitions, not matched frames across lighting conditions. Overlap is an ambiguity observation, not a lighting diagnosis. No automatic estimator change.')
    (output/'comparison-summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    manifest['status']='complete';manifest['analysis_summary']=str(output/'comparison-summary.json');save_manifest(root,manifest)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=Path('models/face_landmarker.task'))
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:
        record(args.model,args.output,camera=args.camera)
        result=compare(args.output)
    except (ValueError,OSError,RuntimeError,EOFError,KeyboardInterrupt) as exc:
        parser.exit(2,f'Comparison stopped: {exc or type(exc).__name__}\n')
    print('\nComparison saved. Original recordings were preserved; no estimator settings changed.')
    for row in result['conditions']:
        count=row['status_counts'].get('estimate',0)
        value='unavailable' if row['mean_displayed_bpm'] is None else f"{row['mean_displayed_bpm']:.1f} BPM"
        print(f"{row['id'].upper()} (flashlight {row['flashlight']}): {count}/{row['finalized_windows']} readings; mean {value}")
    print('Background overlap is diagnostic information, not proof of a false pulse.')


if __name__=='__main__':main()
