"""Guide three local flashlight recordings and compare their saved diagnostics."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from summarize_tracking import run as tracking_audit
from pulsetrace.sample_archive import SampleReader,provenance

PROTOCOL=Path(__file__).parents[1]/'examples/lighting-comparison/protocol.json'
CONDITIONS=(('a1','off'),('b','on'),('a2','off'))


def lighting_audit(source,events,output):
    from audit_lighting_session import run
    return run(source,events,output)


def save_manifest(root,manifest):
    temporary=root/'comparison.tmp'
    temporary.write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    temporary.replace(root/'comparison.json')


def capture_in_process(model,output,camera):
    if Path(output).exists():raise FileExistsError('Recording folder already exists: '+str(output))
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


def capture_session(model,output,camera):
    output=Path(output)
    if output.exists():raise FileExistsError('Recording folder already exists: '+str(output))
    command=[sys.executable,str(Path(__file__).resolve()),'--capture-only',
             '--model',str(Path(model).resolve()),'--camera',str(camera),'--output',str(output.resolve())]
    try:
        result=subprocess.run(command,stdin=subprocess.DEVNULL,check=False,timeout=120)
    except subprocess.TimeoutExpired as exc:
        raise OSError('Camera process did not finish; saved recording files were preserved') from exc
    if result.returncode:
        raise OSError(f'Camera process stopped (exit {result.returncode}); saved recording files were preserved')
    path=output/'stream-summary.json'
    if not path.is_file():raise OSError('Camera process did not save a completed summary')
    return json.loads(path.read_text())


def manual_reference(condition,ask):
    if 'manual_average_bpm' in condition:return
    while True:
        answer=ask(f"Manual average BPM during {condition['id'].upper()}, if measured (Enter to skip): ").strip()
        if not answer:condition['manual_average_bpm']=None;return
        try:value=float(answer)
        except ValueError:value=float('nan')
        if np.isfinite(value) and value>0:condition['manual_average_bpm']=value;return
        print('Enter a positive BPM number, or press Enter to skip.')


def validate_completed(folder,condition,protocol):
    source=folder/'samples.jsonl'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if condition.get('sample_archive_sha256',digest)!=digest:
        raise ValueError('Completed sample archive changed; resume stopped')
    with SampleReader(source) as reader:header=reader.header;times=[s.time for s in reader]
    summary=json.loads((folder/'stream-summary.json').read_text())
    if summary.get('mode')!='webcam' or summary.get('interrupted') or not times or times[-1]<59.:
        raise ValueError('Saved condition is incomplete; use a fresh comparison folder')
    if summary.get('saved_samples')!=len(times):raise ValueError('Saved sample counts differ; resume stopped')
    if header.get('provenance')!=provenance():
        raise ValueError('Estimator code or packages changed; use a fresh comparison folder')
    settings=comparable_settings(header,summary)
    if settings['synthetic']:raise ValueError('A synthetic recording cannot be resumed as a camera comparison')
    validate_settings(settings,protocol['capture'])
    tracking=summary.get('tracking_diagnostics',{})
    if tracking.get('samples_sha256')!=digest or tracking.get('log_sha256')!=hashlib.sha256((folder/'tracking.jsonl').read_bytes()).hexdigest():
        raise ValueError('Completed tracking files do not match; resume stopped')
    events=[json.loads(line) for line in (folder/'stream.jsonl').read_text().splitlines()]
    if not events or events[-1]!=summary:raise ValueError('Completed event summary differs; resume stopped')
    condition['status']='complete';condition['sample_archive_sha256']=digest


def record(model,root,*,camera=0,ask=input,capture=capture_session,resume=False):
    model,root=Path(model),Path(root)
    if not model.is_file():raise ValueError('Face model not found: '+str(model))
    if camera<0:raise ValueError('Camera index must be nonnegative')
    raw=PROTOCOL.read_bytes();protocol=json.loads(raw)
    if (protocol.get('version')!=1 or protocol.get('seconds_per_condition')!=60 or
        [(r['id'],r['flashlight']) for r in protocol['conditions']]!=list(CONDITIONS)):
        raise ValueError('Unexpected lighting comparison protocol')
    model_hash=hashlib.sha256(model.read_bytes()).hexdigest()
    recorder_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if resume:
        manifest=json.loads((root/'comparison.json').read_text())
        if manifest.get('status')=='complete':raise ValueError('This comparison is already complete')
        if (manifest.get('version')!=1 or manifest.get('protocol')!=protocol or
            manifest.get('protocol_sha256')!=hashlib.sha256(raw).hexdigest() or
            manifest.get('model_sha256')!=model_hash or manifest.get('camera')!=camera or
            [(r.get('id'),r.get('flashlight')) for r in manifest.get('conditions',[])]!=list(CONDITIONS)):
            raise ValueError('Resume requires the original protocol, model, camera and condition order')
        pending=False
        for condition in manifest['conditions']:
            folder=root/condition['id'];state=condition.get('status')
            if state=='complete' or state=='recording' and folder.exists():
                if pending:raise ValueError('Completed conditions are out of order; resume stopped')
                validate_completed(folder,condition,protocol)
            elif state=='pending' and not folder.exists():pending=True
            else:raise ValueError('A partial recording exists; preserve it and use a fresh comparison folder')
        manifest.setdefault('resumes',[]).append(dict(utc=datetime.now(timezone.utc).isoformat(),recorder_sha256=recorder_hash))
    else:
        root.mkdir(parents=True,exist_ok=False)
        manifest=dict(version=1,status='preparing',created_utc=datetime.now(timezone.utc).isoformat(),
            protocol=protocol,protocol_sha256=hashlib.sha256(raw).hexdigest(),model_sha256=model_hash,camera=camera,
            recorder_sha256=recorder_hash,
            conditions=[dict(id=name,flashlight=state,status='pending') for name,state in CONDITIONS])
    save_manifest(root,manifest)
    try:
        print('Three 60-second runs: flashlight OFF, ON, then OFF again. No video is saved.')
        print('Keep the camera, screen brightness, room lights and your position fixed.')
        print('Keep the top-left background box away from your face and screens.')
        print('Keep the flashlight fixed; use a steady beam during the middle run.')
        if resume:print('Resuming saved comparison. Restore the original camera position, room lights and screen brightness.')
        if 'flashlight_placement' not in manifest:
            manifest['flashlight_placement']=ask('Where will the flashlight be aimed or bounced? ').strip() or 'Not reported'
        else:print('Saved flashlight placement:',manifest['flashlight_placement'])
        for condition in manifest['conditions']:
            name,state=condition['id'],condition['flashlight']
            if condition['status']=='complete':
                print(f'{name.upper()} is already saved; keeping its original files.')
                manual_reference(condition,ask);save_manifest(root,manifest)
                continue
            ask(f'\nSet the flashlight {state.upper()} for {name.upper()}. Press Enter when ready: ')
            if hashlib.sha256(model.read_bytes()).hexdigest()!=model_hash:
                raise ValueError('Face model changed between conditions')
            if PROTOCOL.read_bytes()!=raw:raise ValueError('Comparison protocol changed between conditions')
            condition['status']='recording';condition['capture_transport']='isolated_process'
            manifest['status']='recording';save_manifest(root,manifest)
            summary=capture(model,root/name,camera)
            with SampleReader(root/name/'samples.jsonl') as reader:times=[s.time for s in reader]
            if summary.get('interrupted') or not times or times[-1]<59.:
                condition['status']='incomplete'
                raise ValueError('Recording stopped early; originals are saved. Start a fresh comparison in a new folder.')
            condition['status']='complete'
            condition['sample_archive_sha256']=hashlib.sha256((root/name/'samples.jsonl').read_bytes()).hexdigest()
            save_manifest(root,manifest)
            manual_reference(condition,ask)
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


def validate_settings(settings,expected):
    config=settings['configuration'] or {}
    expected_timing=dict(window_seconds=12.,step_seconds=6.,lookahead_seconds=.5,max_gap_seconds=.25)
    if (any(config.get(k)!=expected[k] for k in ('primary_source','method','consensus','window_policy','agreement_policy')) or
        config.get('min_peak_fraction',.35)!=expected['min_peak_fraction'] or
        any(config.get(k)!=v for k,v in expected_timing.items()) or settings['sampling']!=expected['sampling'] or
        settings['requested_size']!=expected['size'] or settings['delivered_shape'] is None or
        settings['processing_shape'] is None or not settings['background'] or not settings['tracking'] or
        settings['background'].get('roi')!=expected['background_roi']):
        raise ValueError('Comparison requires larger-face main mode and all planned capture diagnostics')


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
    validate_settings(settings,expected)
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
            capture_transport=condition.get('capture_transport','legacy_in_process'),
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
        resumes=manifest.get('resumes',[]),
        protocol_sha256=manifest['protocol_sha256'],flashlight_placement=manifest['flashlight_placement'],
        reference='Manual averages are descriptive; no per-window accuracy scores or fitted parameters',
        interpretation='Separate acquisitions, not matched frames across lighting conditions. Overlap is an ambiguity observation, not a lighting diagnosis. Any recorded resume adds a time gap/setup-continuity confound. No automatic estimator change.')
    (output/'comparison-summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    manifest['status']='complete';manifest['analysis_summary']=str(output/'comparison-summary.json');save_manifest(root,manifest)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=Path('models/face_landmarker.task'))
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true',help='Preserve validated complete runs and continue an unfinished comparison')
    parser.add_argument('--capture-only',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    try:
        if args.capture_only:
            if args.resume:raise ValueError('Capture worker cannot resume a comparison')
            capture_in_process(args.model,args.output,args.camera)
            return
        record(args.model,args.output,camera=args.camera,resume=args.resume)
        destination=args.output/'analysis';attempt=1
        while destination.exists():
            attempt+=1;destination=args.output/f'analysis-{attempt}'
        result=compare(args.output,output=destination)
    except (ValueError,OSError,RuntimeError,EOFError,KeyboardInterrupt) as exc:
        parser.exit(2,f'Comparison stopped: {exc or type(exc).__name__}\n')
    print('\nComparison saved. Original recordings were preserved; no estimator settings changed.')
    for row in result['conditions']:
        count=row['status_counts'].get('estimate',0)
        value='unavailable' if row['mean_displayed_bpm'] is None else f"{row['mean_displayed_bpm']:.1f} BPM"
        print(f"{row['id'].upper()} (flashlight {row['flashlight']}): {count}/{row['finalized_windows']} readings; mean {value}")
    print('Background overlap is diagnostic information, not proof of a false pulse.')


if __name__=='__main__':main()
