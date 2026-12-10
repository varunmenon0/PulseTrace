"""Recorded streaming replay, optional batch audit, and local webcam runner."""
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import queue
import time

import cv2
import numpy as np

from .sampling import FrameSampler, samples_to_extraction
from .streaming import PulseStream
from .sample_archive import SampleWriter, SampleReader, provenance
from .agreement import ACTIVE_AGREEMENT_POLICIES, agreement_withheld_reason, METHOD_AGREEMENT_TOLERANCE_BPM


@contextmanager
def event_log(output, metadata):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output/'stream.jsonl').open('w') as file:
        def emit(value):
            file.write(json.dumps(value, allow_nan=False)+'\n')
            file.flush()
        emit(dict(type='session', **metadata))
        yield emit


def configuration(engine):
    result=dict(method=engine.method, consensus=engine.consensus,
                window_policy=engine.window_policy, window_seconds=engine.window_seconds,
                step_seconds=engine.step_seconds, lookahead_seconds=engine.lookahead_seconds,
                max_gap_seconds=engine.max_gap, max_buffer_samples=engine.max_samples,
                quality_diagnostics_version=1,
                patch_diagnostics_version=0 if engine.primary_source=='face-skin' and not engine.comparison_diagnostics else 1,
                agreement_policy=engine.agreement_policy,
                agreement_tolerance_bpm=METHOD_AGREEMENT_TOLERANCE_BPM,
                threshold_status='Unvalidated engineering heuristics')
    if engine.min_peak_fraction!=.35:result['min_peak_fraction']=engine.min_peak_fraction
    if engine.primary_source!='patches':result['primary_source']=engine.primary_source
    if engine.primary_source=='face-skin':
        result['comparison_diagnostics'] = engine.comparison_diagnostics
    if engine.stability_policy != 'off':
        from .live_stability import configuration as stability_configuration
        result['stability_policy'] = engine.stability_policy
        result['stability_configuration'] = stability_configuration()
    if engine.contour_fallback is not None:
        from .contour_fallback import VERSION
        result['contour_fallback'] = VERSION
    return result


def verify_batch(groups, readings, engine):
    """Compare identical samples and finalized windows; reference labels never enter."""
    from .regional_quality import build_regional_comparison

    checked = 0
    pending = 0
    for session, samples in groups.items():
        if len(samples) < 2:
            continue
        extraction = samples_to_extraction(samples)
        # Construct the requested schedule rather than assuming the legacy 6s stride.
        starts=np.arange(samples[0].time,samples[-1].time-12+float(np.median(np.diff(extraction.time)))*1.1+1e-9,engine.step_seconds)
        report = build_regional_comparison(extraction, consensus_policy=engine.consensus,window_starts=starts,
                                          window_policy=engine.window_policy,min_peak_fraction=engine.min_peak_fraction,
                                          include_diagnostics=engine.agreement_policy == "regional-tiebreak")
        actual = [r for r in readings if r.session == session]
        eligible = [w for w in report['windows'] if w['end_s']+.5 <= samples[-1].time+1e-9]
        pending += len(report['windows'])-len(eligible)
        if len(actual) != len(eligible):
            raise ValueError('Streaming/batch finalized-window counts differ')
        for reading, row in zip(actual, eligible):
            expected_skin=None
            if engine.primary_source=='face-skin' or any(s.face_skin is not None for s in samples):
                from .face_skin import compare_window
                expected_skin=compare_window(samples,row,min_peak_fraction=engine.min_peak_fraction,window_policy=engine.window_policy)
                if reading.to_dict()['quality'].get('face_skin_pos')!=expected_skin:
                    raise ValueError('Streaming/batch larger-face diagnostic differs')
                if engine.primary_source=='face-skin' and engine.agreement_policy in ACTIVE_AGREEMENT_POLICIES:
                    expected_green=compare_window(samples,row,method='green',min_peak_fraction=engine.min_peak_fraction,
                                                  window_policy=engine.window_policy)
                    if reading.to_dict()['quality'].get('face_skin_green')!=expected_green:
                        raise ValueError('Streaming/batch larger-face green comparison differs')
                    if engine.agreement_policy == 'regional-tiebreak':
                        from .face_skin import regional_tiebreak
                        from .agreement import method_agreement
                        check = method_agreement(expected_green['bpm'], expected_skin['bpm'])
                        expected_support = None
                        if check['status'] == 'method_disagreement':
                            expected_support = regional_tiebreak(samples, row['quality'], expected_skin['bpm'])
                        if reading.to_dict()['quality']['method_agreement'].get('regional_support') != expected_support:
                            raise ValueError('Streaming/batch regional tiebreak differs')
            expected = row['methods'][engine.method]['twelve_patches']['regional_gate']
            bpm = expected['bpm_candidate']
            equal = (bpm is None and reading.bpm is None) or (bpm is not None and reading.bpm is not None
                                                                           and abs(bpm-reading.bpm) < 1e-8)
            support = extraction.time[(extraction.time >= row['start_s']) & (extraction.time < row['end_s'])]
            begin, end = (float(support[0]), float(support[-1])) if len(support) else (None, None)
            expected_support=tuple(expected['support'])
            begin,end=row.get('analysis_start_s',begin),row.get('analysis_end_s',end)
            if engine.primary_source=='face-skin':
                bpm=expected_skin['bpm']
                equal=(bpm is None and reading.bpm is None) or (bpm is not None and reading.bpm is not None and abs(bpm-reading.bpm)<1e-8)
                expected_support=('face_skin',) if bpm is not None else ()
                begin,end=expected_skin.get('analysis_start_s',begin),expected_skin.get('analysis_end_s',end)
                if reading.unavailable_reason!=expected_skin['reason']:
                    raise ValueError('Streaming/batch larger-face rejection differs')
            if (not equal or reading.start_s != row['start_s'] or expected_support != reading.support
                    or reading.analysis_start_s != begin or reading.analysis_end_s != end):
                raise ValueError('Streaming/batch estimates, support or intervals differ')
            checked += 1
    result = dict(passed=True, compared_windows=checked, unfinalized_batch_windows=pending,
                scope='Raw estimator decisions and selected support; presentation flags are separate',
                note='Same tracked samples; parity is not physiological validation or a throughput benchmark')
    if engine.stability_policy == 'flag':
        from .live_stability import StabilityGuard, observed_rgb
        for session, samples in groups.items():
            guard = StabilityGuard(engine.max_samples)
            actual = iter(r for r in readings if r.session == session)
            reading = next(actual, None)
            for sample in samples:
                guard.push(sample.time, observed_rgb(sample))
                while reading is not None and sample.time >= reading.observed_at_s:
                    q = reading.to_dict()['quality']
                    if engine.window_policy == 'continuous':
                        a, b = q['selected_support_start_s'], q['selected_support_end_s']
                    else:
                        chosen = [s.time for s in samples if reading.start_s <= s.time < reading.end_s]
                        a, b = (chosen[0], chosen[-1]) if chosen else (None, None)
                    expected = guard.evaluate(reading.bpm, reading.start_s, reading.end_s, a, b,
                        eligible=reading.bpm is not None and agreement_withheld_reason(q.get('method_agreement')) is None)
                    if expected != q['live_stability']:
                        raise ValueError('Causal replay of stability flags differs')
                    reading = next(actual, None)
        result['stability_causal_replay'] = True
    return result


def replay(video, tracker, output, *, sampling='fractional', method='pos', consensus='patch',
           window_policy='continuous', verify=False, synthetic=False, agreement_policy='off',min_peak_fraction=.35,face_skin_diagnostic=False,
           primary_source='patches', stability_policy='off', comparison_diagnostics=None):
    from .video import VideoReader

    engine = PulseStream(method=method, consensus=consensus, window_policy=window_policy,
                         agreement_policy=agreement_policy,min_peak_fraction=min_peak_fraction,primary_source=primary_source,
                         stability_policy=stability_policy, comparison_diagnostics=comparison_diagnostics)
    face_skin_diagnostic=face_skin_diagnostic or primary_source=='face-skin'
    patches = primary_source=='patches' or engine.comparison_diagnostics
    sampler = FrameSampler(sampling=sampling,face_skin_diagnostic=face_skin_diagnostic, patches=patches)
    groups, readings = {}, []  # Populated only by the explicitly requested full-session audit.
    frames = 0
    last_state = None
    started = time.perf_counter()
    metadata = dict(mode='recorded_streaming_replay', synthetic=synthetic,
            sampling=sampling, audit_retains_full_session=verify, configuration=configuration(engine),
            rgb_samples_saved=True, samples_file='samples.jsonl', frames_saved=False,
            timing='Decoded source timestamps; unpaced replay; EOF does not finalize incomplete look-ahead')
    metadata['patch_measurements'] = bool(patches)
    if face_skin_diagnostic:metadata['face_skin_diagnostic']=dict(method='pos',mask_version=1,
        use='primary' if primary_source=='face-skin' else 'diagnostic_only')
    with event_log(output, metadata) as emit, SampleWriter(Path(output)/'samples.jsonl', metadata) as archive:
        with VideoReader(video) as reader:
            for frame in reader:
                points = tracker.detect(frame.bgr, frame.time)
                if synthetic and hasattr(tracker, 'background_rgb'):
                    tracker.background_rgb.clear()  # Fixture diagnostics are not needed by the streaming engine.
                sample = sampler.sample(frame.bgr, points, frame.time)
                archive.write(sample)
                new = engine.push(sample)
                frames += 1
                for reading in new:
                    emit(reading.to_dict())
                if verify:
                    groups.setdefault(engine.session, []).append(sample)
                    readings.extend(new)
                state = engine.state()
                key = (state['status'], state['session'])
                if key != last_state:
                    emit(dict(type='state', source_time_s=frame.time, **state))
                    last_state = key
        audit = verify_batch(groups, readings, engine) if verify else None
        summary = dict(type='summary', mode='recorded_streaming_replay', synthetic=synthetic,
            frames=frames, timestamp_fallbacks=reader.timestamp_fallbacks, finalized_windows=engine.finalized_windows,
            saved_samples=archive.count, samples_file='samples.jsonl',
            estimated_windows=engine.estimated_windows-engine.uncertain_windows+engine.contour_recovered_windows,
            raw_estimated_windows=engine.estimated_windows, uncertain_windows=engine.uncertain_windows,
            resets=engine.resets, batch_parity=audit,
            final_state=engine.state(), processing_seconds=time.perf_counter()-started,
            incomplete_tail_policy='No EOF flush or fabricated future samples')
        if metadata.get('face_skin_diagnostic'):
            summary['face_skin_diagnostic']=dict(finalized_windows=engine.face_skin_windows,
                candidate_windows=engine.face_skin_candidates,applied_to_primary=engine.primary_source=='face-skin')
        emit(summary)
    (Path(output)/'stream-summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    return summary


def replay_samples(source, output, *, method=None, consensus=None, window_policy=None, verify=False,
                   agreement_policy=None,min_peak_fraction=None,primary_source=None,stability_policy=None,
                   comparison_diagnostics=None, step_seconds=None):
    """Reprocess archived measurements without a camera, face model, or expected BPM."""
    import hashlib

    source, output = Path(source), Path(output)
    if output.resolve() == source.parent.resolve() or source.resolve() in {
            (output/'stream.jsonl').resolve(), (output/'stream-summary.json').resolve()}:
        raise ValueError('Replay output would overwrite its input archive')
    with source.open('rb') as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda:file.read(1024*1024), b''):
            digest.update(chunk)
    with SampleReader(source) as archive:
        metadata = archive.header['metadata']
        saved = metadata.get('configuration', {})
        if not isinstance(saved, dict) or any(saved.get(k) != expected for k,expected in (
                ('window_seconds',12),('lookahead_seconds',.5),('max_gap_seconds',.25))) or saved.get('step_seconds') not in (2.,6.):
            raise ValueError('Archived timing configuration does not match this streaming engine')
        if (agreement_policy is None and saved.get('agreement_policy') in ACTIVE_AGREEMENT_POLICIES
                and saved.get('agreement_tolerance_bpm') != METHOD_AGREEMENT_TOLERANCE_BPM):
            raise ValueError('Archived disagreement tolerance does not match this presentation policy')
        if stability_policy is None and saved.get('stability_policy', 'off') != 'off':
            from .live_stability import configuration as stability_configuration
            if saved.get('stability_configuration') != stability_configuration():
                raise ValueError('Archived stability settings do not match this policy version; select an explicit override')
        engine = PulseStream(method=method if method is not None else saved.get('method'),
                             consensus=consensus if consensus is not None else saved.get('consensus'),
                             window_policy=window_policy if window_policy is not None else saved.get('window_policy'),
                             max_samples=saved.get('max_buffer_samples',10000),
                             agreement_policy=agreement_policy if agreement_policy is not None else
                                 saved.get('agreement_policy','off'),
                             min_peak_fraction=saved.get('min_peak_fraction',.35) if min_peak_fraction is None else min_peak_fraction,
                             primary_source=saved.get('primary_source','patches') if primary_source is None else primary_source,
                             stability_policy=saved.get('stability_policy','off') if stability_policy is None else stability_policy,
                             comparison_diagnostics=saved.get('comparison_diagnostics',True) if comparison_diagnostics is None else comparison_diagnostics,
                             step_seconds=saved.get('step_seconds',6.) if step_seconds is None else step_seconds,
                             contour_fallback=bool(saved.get('contour_fallback')))
        if engine.contour_fallback is not None:
            from .contour_fallback import VERSION
            if saved.get('contour_fallback') != VERSION or metadata.get('contour_fallback') != VERSION:
                raise ValueError('Archived contour fallback configuration does not match this version')
        if engine.primary_source=='face-skin' and not metadata.get('face_skin_diagnostic'):
            raise ValueError('Face-skin primary mode requires an archive recorded with larger-face samples')
        if metadata.get('patch_measurements') is False and (engine.primary_source=='patches' or engine.comparison_diagnostics):
            raise ValueError('This archive contains no patch measurements; use the larger-face path without comparison diagnostics')
        groups, readings = {}, []
        count = 0
        session = dict(mode='sample_replay', synthetic=metadata.get('synthetic',False),
                       source_sha256=digest.hexdigest(), archived_configuration=saved,
                       configuration=configuration(engine), provenance=provenance(),
                       archive_provenance=archive.header.get('provenance'),
                       audit_retains_full_session=verify, frames_saved=False,
                       timing='Original sampled timestamps; unpaced replay without camera access')
        if metadata.get('face_skin_diagnostic'):
            session['face_skin_diagnostic']=dict(metadata['face_skin_diagnostic'],
                use='primary' if engine.primary_source=='face-skin' else 'diagnostic_only')
        with event_log(output, session) as emit:
            for sample in archive:
                new = engine.push(sample)
                count += 1
                for reading in new:
                    emit(reading.to_dict())
                if verify:
                    groups.setdefault(engine.session, []).append(sample)
                    readings.extend(new)
            if not count:
                raise ValueError('Sample archive contains no measurements')
            audit = verify_batch(groups, readings, engine) if verify else None
            summary = dict(type='summary', mode='sample_replay', samples=count,
                source_sha256=digest.hexdigest(), finalized_windows=engine.finalized_windows,
                estimated_windows=engine.estimated_windows-engine.uncertain_windows+engine.contour_recovered_windows,
                raw_estimated_windows=engine.estimated_windows, uncertain_windows=engine.uncertain_windows,
                resets=engine.resets, batch_parity=audit,
                final_state=engine.state(), frames_saved=False)
            if engine.contour_fallback is not None:
                summary['contour_recovered_windows'] = engine.contour_recovered_windows
            if metadata.get('face_skin_diagnostic'):
                summary['face_skin_diagnostic']=dict(finalized_windows=engine.face_skin_windows,
                    candidate_windows=engine.face_skin_candidates,applied_to_primary=engine.primary_source=='face-skin')
            emit(summary)
    (output/'stream-summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    return summary


def quality_color(percent):
    """Presentation-only red/yellow/green ramp; no estimator thresholds change."""
    if percent is None:
        return '#AEAEB2'
    stops = [(0., (217, 74, 69)), (35., (217, 74, 69)),
             (60., (213, 165, 43)), (85., (42, 150, 97)), (100., (42, 150, 97))]
    value = float(np.clip(percent, 0, 100))
    for (a, left), (b, right) in zip(stops, stops[1:]):
        if value <= b:
            color = [round(x+(y-x)*(value-a)/(b-a)) for x,y in zip(left,right)]
            return '#'+''.join(f'{c:02X}' for c in color)


def preview_frame(bgr, points, state, now, background=None):
    """A simple live view; no waveform is fabricated between completed readings."""
    from PIL import Image, ImageDraw
    from .demo_layout import text, clock

    face = bgr.copy()
    if background is not None:
        left,top,right,bottom=background['bounds']
        color=(146,117,86) if background['status']=='available' else (70,90,180)
        cv2.rectangle(face,(left,top),(right-1,bottom-1),color,2,cv2.LINE_AA)
    image = Image.new('RGB', (1120, 700), '#FBFBFD')
    draw = ImageDraw.Draw(image)
    text(draw, 'PulseTrace', (40, 30), 28, bold=True)
    text(draw, f'Camera session · {clock(now)}', (1080, 38), 16, '#6E6E73', right=True)
    draw.line((40, 90, 1080, 90), fill='#E5E5EA')
    h, w = face.shape[:2]
    scale = min(640/w, 480/h)
    video = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB)).resize((round(w*scale), round(h*scale)))
    image.paste(video, (40+(640-video.width)//2, 120+(480-video.height)//2))
    face_primary=state.get('primary_source')=='face-skin'
    retained=state['status']=='retained'
    title = 'Last heart-rate estimate' if retained else 'Estimated heart rate'
    if state.get('display_median_windows', 0) > 1:
        title = 'Smoothed heart rate'
    text(draw, title, (730, 130), 21, '#6E6E73')
    value = '—' if state['bpm'] is None else f"{state['bpm']:.1f}"
    text(draw, value, (723, 185), 85, '#6E6E73' if retained else '#1D1D1F')
    if state['bpm'] is not None:
        text(draw, 'BPM', (730, 285), 20, '#6E6E73')
    labels = dict(measuring='Gathering clean video', waiting_for_face='Position one face in view',
                  capture_stalled='Camera paused · reading cleared', estimate='Completed-window estimate',
                  unavailable='Signal too weak for a reading', uncertain='Checking the signal',
                  stabilizing='Waiting for steady light', preparing='Preparing camera',
                  retained='Updating · showing last estimate')
    scan=state.get('scan')
    preparing=scan is not None and not scan['first_analysis_complete']
    if preparing:
        # This number means preparation/collection progress, not pulse confidence.
        draw.rectangle((720, 120, 1090, 325),fill='#FBFBFD')
        text(draw,'Preparing your reading',(730,130),21,'#6E6E73')
        text(draw,f"{scan['progress_percent']}%",(723,185),75)
        text(draw,'Scan progress',(730,285),17,'#6E6E73')
        if state['status'] in ('preparing','measuring'):
            labels[state['status']]=scan['message'] or 'Hold still · collecting signal'
    row = state['latest_window']
    if row is not None and row.get('measurement_source') == 'contour_fallback':
        labels['estimate'] = 'Regional fallback estimate'
    unavailable_detail=None
    if state['status']=='uncertain' and row is not None:
        labels['uncertain'] = dict(image_unstable='Light changed during this window',
            insufficient_method_support='Signal needs confirmation',
            stability_initializing='Establishing a stable reading',
            temporal_deviation='Rate change needs another window').get(row.get('unavailable_reason'),labels['uncertain'])
    if state['status']=='unavailable' and row is not None:
        if row.get('unavailable_reason')=='quality_exclusion':
            labels['unavailable']='Tracking changes interrupted this window'
            quality=row.get('quality',{})
            longest=quality.get('longest_clean_pair',{}).get('duration_s')
            minimum=quality.get('minimum_continuous_seconds')
            if quality.get('window_policy')=='continuous' and longest is not None and minimum is not None:
                unavailable_detail=f'Clean stretch: {longest:.1f}s / {minimum:g}s needed'
        elif row.get('unavailable_reason')=='insufficient_pulse_support':
            labels['unavailable']='No consistent estimate this window'
            unavailable_detail='Face-region estimates did not agree'
        elif face_primary:
            labels['unavailable']='Reading unavailable'
            unavailable_detail=dict(spectral_rejection='Signal is too diffuse this window',
                original_quality_exclusions='Tracking changes interrupted this window',
                missing_face_skin_samples='Face signal interrupted this window').get(row.get('unavailable_reason'))
    text(draw, labels[state['status']], (730, 350), 16, '#6E6E73')
    if state['status'] == 'uncertain':
        text(draw, 'Waiting for a consistent window', (730, 390), 16, '#6E6E73')
    if unavailable_detail is not None:
        text(draw,unavailable_detail,(730,390),16,'#6E6E73')
    if retained:
        text(draw,f"Last update {state['held_estimate']['age_seconds']:.1f}s ago",(730,390),16,'#6E6E73')
    elif state['bpm'] is not None and row['analysis_start_s'] is not None:
        text(draw, f"{clock(round(row['analysis_start_s']))}–{clock(round(row['analysis_end_s']))} analyzed", (730, 390), 16, '#6E6E73')
    elif state['status'] == 'measuring' and state['next_available_at_s'] is not None:
        remaining = max(0, state['next_available_at_s']-now)
        text(draw, f'First window in {remaining:.1f}s', (730, 390), 16, '#6E6E73')
    from .face_skin import signal_quality
    quality = signal_quality(row, state.get('measurement_status',state['status'])) if face_primary else dict(percent=None)
    percent = quality['percent']
    color = quality_color(percent)
    text(draw, 'Signal quality', (730, 450), 17, '#6E6E73')
    text(draw, '—' if percent is None else f'{percent}%', (730, 482), 34, color)
    draw.rounded_rectangle((730, 535, 1060, 543), radius=4, fill='#E5E5EA')
    if percent is not None and percent > 0:
        draw.rounded_rectangle((730, 535, 730+330*percent/100, 543), radius=4, fill=color)
    text(draw, 'Latest window signal clarity' if retained else 'Quality reflects signal clarity', (730, 560), 14, '#6E6E73')
    if scan is not None:
        text(draw,scan['controls_label'],(730,590),13,'#6E6E73')
    guidance=state.get('capture_guidance')
    tip='Keep still in steady, diffuse light' if guidance is None else guidance['message']
    if state['status']=='capture_stalled':tip='Waiting for camera frames'
    text(draw,tip,(40,630),17,'#6E6E73' if guidance is None or guidance['reason'] is None else '#9A681B')
    if background is not None:
        label='Recording selected background' if background['status']=='available' else dict(
            face_not_tracked='Background paused · face not tracked',
            invalid_face_geometry='Background paused · face tracking unavailable',
            face_overlaps_background='Move your face away from the background box',
            insufficient_pixels='Background box is too small').get(background['reason'],'Background unavailable')
        text(draw,label,(40,606),14,'#567592' if background['status']=='available' else '#B45445')
    text(draw, f"12-second windows · {state.get('update_seconds',6):g}-second updates", (40, 668), 14, '#6E6E73')
    text(draw, 'Press Q or Esc to stop', (1080, 668), 14, '#6E6E73', right=True)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def webcam(tracker, output, *, device=0, sampling='fractional', method='pos', consensus='patch',
           window_policy='continuous', seconds=None, preview=True, agreement_policy='flag', background_roi=None,
           tracking_diagnostics=False,min_peak_fraction=.35,face_skin_diagnostic=False,capture_size=(640,480),primary_source='face-skin',
           stability_policy='off', comparison_diagnostics=None, step_seconds=6.,
           prepare_seconds=0., camera_controls='off', hold_seconds=0., face_sampling_comparison=False, confirm_readings=False,
           contour_fallback=False, smooth_readings=True):
    from .capture import CameraSession
    from .capture import validate_capture_size
    capture_size=validate_capture_size(capture_size)

    if seconds is not None and (not np.isfinite(seconds) or seconds <= 0):
        raise ValueError('seconds must be positive and finite')
    if not np.isfinite(prepare_seconds) or not 0<=prepare_seconds<=30:
        raise ValueError('Preparation time must be between 0 and 30 seconds')
    if camera_controls not in ('off','auto-lock'):
        raise ValueError('Unknown camera controls policy')
    if camera_controls=='auto-lock' and prepare_seconds==0:
        raise ValueError('Camera locking requires preparation; use --camera-controls off to skip it')
    if face_sampling_comparison and contour_fallback:
        raise ValueError('Contour fallback cannot be combined with a face sampling comparison')
    if face_sampling_comparison and primary_source!='face-skin':
        raise ValueError('Face sampling comparison requires the larger-face primary source')
    if face_sampling_comparison and (method!='pos' or agreement_policy!='flag' or stability_policy!='off'):
        raise ValueError('Face sampling comparison requires POS, agreement flag and stability off')
    if face_sampling_comparison and Path(output).exists():
        raise ValueError('Choose a new output folder for the paired face sampling capture')
    from .display_hold import HoldLastEstimate
    display=HoldLastEstimate(hold_seconds, confirmation_step=step_seconds if confirm_readings else None,
                             smooth_readings=smooth_readings)
    from .capture_guidance import CaptureGuidance, CONFIG as GUIDANCE_CONFIG, guidance_for_state
    guidance=CaptureGuidance();latest_guidance=None
    engine = PulseStream(method=method, consensus=consensus, window_policy=window_policy,
                         agreement_policy=agreement_policy,min_peak_fraction=min_peak_fraction,primary_source=primary_source,
                         stability_policy=stability_policy, comparison_diagnostics=comparison_diagnostics,
                         step_seconds=step_seconds, contour_fallback=contour_fallback)
    from .scan_preparation import ScanPreparation
    preparation=ScanPreparation(prepare_seconds)
    face_skin_diagnostic=face_skin_diagnostic or primary_source=='face-skin'
    sampler = FrameSampler(sampling=sampling,background_roi=background_roi,tracking_diagnostics=tracking_diagnostics,
                           face_skin_diagnostic=face_skin_diagnostic,
                           face_sampling_comparison=face_sampling_comparison,
                           contour_fallback=contour_fallback,
                           patches=primary_source=='patches' or engine.comparison_diagnostics)
    last_state = None
    processing = 0.
    interrupted = False
    metadata = dict(mode='webcam', synthetic=False, sampling=sampling,
            configuration=configuration(engine), frames_saved=False,
            rgb_samples_saved=True, samples_file='samples.jsonl',
            capture_pipeline='independent_latest_frame', capture_timing_version=1,
            timing='Independent acquisition; monotonic frame-read completion times, not camera exposure timestamps')
    metadata['patch_measurements'] = bool(sampler.patches)
    metadata['capture_guidance']=GUIDANCE_CONFIG
    if confirm_readings:
        metadata['display_confirmation'] = dict(consecutive_windows=2, tolerance_bpm=5, step_seconds=step_seconds)
    if contour_fallback:
        metadata['contour_fallback'] = metadata['configuration']['contour_fallback']
    if smooth_readings:
        metadata['display_smoothing'] = dict(method='median', max_windows=display.smoothing_windows,
                                             history_seconds=display.smoothing_seconds)
    if hold_seconds:metadata['display_hold']=display.configuration()
    metadata['scan_preparation']=dict(minimum_face_seconds=prepare_seconds,camera_controls=camera_controls,
        discarded_before_measurement=True,progress='Preparation and first-window collection, not confidence')
    metadata['capture_resolution']=dict(requested=None if capture_size is None else list(capture_size),
        fallback='Aspect-preserving downscale before tracking/sampling; never upscale',
        timing='Original read-completion timestamps retained; sampling work includes resizing')
    if sampler.background_roi is not None:
        metadata['background_reference']=dict(roi=list(sampler.background_roi),coordinates='normalized XYWH',
            face_exclusion='whole ROI rejected on overlap with 10%-padded landmark bounds',
            use='recording only; no live lighting screen',skin_detection=False)
    background_counts={}
    if face_skin_diagnostic:metadata['face_skin_diagnostic']=dict(method='pos',mask_version=1,
        use='primary' if primary_source=='face-skin' else 'diagnostic_only')
    if tracking_diagnostics:
        from .tracking_observer import TrackingObserver
        import hashlib
        from . import tracking_observer
        metadata['tracking_diagnostics']=dict(file='tracking.jsonl',configuration=TrackingObserver.configuration(),
            source_sha256=hashlib.sha256(Path(tracking_observer.__file__).read_bytes()).hexdigest())
    tracking_counts={}
    if face_sampling_comparison:
        import hashlib
        metadata['face_sampling_comparison']=dict(file='face-sampling.jsonl',configuration=sampler.face_comparison.configuration)
    preparation_samples=0
    with event_log(output, metadata) as emit, SampleWriter(Path(output)/'samples.jsonl', metadata) as archive, \
            ((Path(output)/'tracking.jsonl').open('w') if tracking_diagnostics else nullcontext(None)) as tracking_log, \
            ((Path(output)/'face-sampling.jsonl').open('w') if face_sampling_comparison else nullcontext(None)) as comparison_log:
        if comparison_log:
            comparison_log.write(json.dumps(dict(type='face_sampling_session',**metadata['face_sampling_comparison']))+'\n')
        if tracking_log:
            tracking_log.write(json.dumps(dict(type='tracking_session',**metadata['tracking_diagnostics'],frames_saved=False))+'\n')
            tracking_log.flush()
        try:
            with CameraSession(tracker, sampler, device=device,capture_size=capture_size,
                               controls_policy=camera_controls, video_feedback=True) as camera:
                last_controls=None
                try:
                    while seconds is None or time.monotonic()-camera.started < seconds:
                        try:
                            sample = camera.queue.get(timeout=.05)
                        except queue.Empty:
                            if camera.done.is_set():
                                if camera.error:
                                    raise OSError(camera.error)
                                break
                        else:
                            latest_guidance=guidance.update(sample)
                            controls=camera.statistics().get('camera_controls',dict(status='off',adjusting=False))
                            signature={k:v for k,v in controls.items() if k!='observed_at_s'}
                            if signature!=last_controls:
                                emit(dict(type='camera_controls',source_time_s=sample.time,**controls))
                                last_controls=signature
                            prepared=preparation.update(sample,controls,
                                getattr(camera,'request_controls_lock',lambda:None))
                            if not prepared:
                                preparation_samples+=1
                                state=engine.state(sample.time)
                                state.update(status='preparing',bpm=None,
                                    scan=preparation.presentation(engine,sample.time,controls))
                                state['capture_guidance']=latest_guidance
                                preparation_key = ('preparing', engine.session, None, latest_guidance['reason'])
                                if preparation_key != last_state:
                                    emit(dict(type='state', source_time_s=sample.time, **state))
                                    if latest_guidance['reason'] is not None:
                                        print(json.dumps(dict(status='preparing', bpm=None,
                                                              guidance=latest_guidance['message'])), flush=True)
                                last_state = preparation_key
                            if not prepared:
                                # Preview still runs during preparation. These samples
                                # never enter the archive or estimator, so replay has
                                # the exact same measurement origin and raw inputs.
                                now=time.monotonic()-camera.started
                                if preview:
                                    frame=camera.latest_preview(include_background=True)
                                    if frame is not None:
                                        bgr,points,_,background=frame
                                        cv2.imshow('PulseTrace',preview_frame(bgr,points,state,now,background))
                                    if cv2.waitKey(1)&0xFF in (27,ord('q')):break
                                continue
                            archive.write(sample)
                            if comparison_log:
                                if sample.face_sampling_comparison is None:raise ValueError('Missing paired face sampling observation')
                                comparison_log.write(json.dumps(sample.face_sampling_comparison,allow_nan=False)+'\n');comparison_log.flush()
                            if tracking_log:
                                observation=sample.tracking_observation or dict(type='tracking_observation',time_s=sample.time,
                                    previous_time_s=None,status='unavailable',reason='observation_missing',regions={})
                                tracking_log.write(json.dumps(observation,allow_nan=False)+'\n');tracking_log.flush()
                                label=observation['reason'] or observation['status']
                                tracking_counts[label]=tracking_counts.get(label,0)+1
                            if sample.background is not None:
                                label=sample.background['reason'] or 'available'
                                background_counts[label]=background_counts.get(label,0)+1
                            began = time.perf_counter()
                            readings = engine.push(sample)
                            elapsed = time.perf_counter()-began
                            processing += elapsed
                            for reading in readings:
                                emit(dict(**reading.to_dict(), emitted_at_s=time.monotonic()-camera.started,
                                          computation_seconds=elapsed, capture_timing=camera.statistics()))
                        now = time.monotonic()-camera.started
                        state = engine.state(now)
                        controls=camera.statistics().get('camera_controls',dict(status='off',adjusting=False))
                        state['scan']=preparation.presentation(engine,now,controls)
                        if not preparation.ready:
                            state.update(status='preparing',bpm=None)
                        state=display.update(state,now)
                        current_guidance = guidance_for_state(latest_guidance, state)
                        if current_guidance is not None:
                            state['capture_guidance'] = current_guidance
                        key = (state['status'],state['session'],state['bpm'],
                               None if current_guidance is None else current_guidance['reason'])
                        if smooth_readings:
                            # Emit each measured update even when its displayed median repeats.
                            key += (state.get('measurement_bpm'), (state.get('latest_window') or {}).get('start_s'))
                        if key != last_state:
                            emit(dict(type='state', source_time_s=now, **state))
                            console=dict(status=state['status'],bpm=state['bpm'])
                            if state['status']=='retained':console['last_update_age_seconds']=state['held_estimate']['age_seconds']
                            if current_guidance is not None and current_guidance['reason'] is not None:
                                console['guidance']=current_guidance['message']
                            print(json.dumps(console),flush=True)
                            last_state = key
                        if preview:
                            frame = camera.latest_preview(include_background=True)
                            if frame is not None:
                                bgr, points, _, background = frame
                                cv2.imshow('PulseTrace', preview_frame(bgr, points, state, now,background))
                            keypress = cv2.waitKey(1) & 0xFF
                            if keypress in (27, ord('q')):
                                break
                except KeyboardInterrupt:
                    interrupted = True
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            emit(dict(type='error', status='unavailable', bpm=None, message=str(exc)))
            if isinstance(exc, cv2.error):
                raise OSError('Camera preview failed; try --no-preview: '+str(exc)) from exc
            raise
        finally:
            if preview:
                cv2.destroyAllWindows()
        now=time.monotonic()-camera.started
        summary = dict(type='summary', mode='webcam', sampled_frames=camera.frames,
            dropped_samples=camera.dropped_samples, finalized_windows=engine.finalized_windows,
            estimated_windows=engine.estimated_windows-engine.uncertain_windows+engine.contour_recovered_windows,
            raw_estimated_windows=engine.estimated_windows, uncertain_windows=engine.uncertain_windows,
            resets=engine.resets, interrupted=interrupted,
            final_state=display.update(engine.state(now),now), analysis_seconds=processing,
            saved_samples=archive.count, samples_file='samples.jsonl',
            capture_timing=camera.statistics(),
            frames_saved=False)
        if contour_fallback:
            summary['contour_recovered_windows'] = engine.contour_recovered_windows
        summary['preparation_samples']=preparation_samples
        summary['scan_preparation']=metadata['scan_preparation']
        summary['preparation_outcome']=preparation.phase
        if comparison_log:
            summary['face_sampling_comparison']=dict(metadata['face_sampling_comparison'],
                samples_sha256=hashlib.sha256((Path(output)/'samples.jsonl').read_bytes()).hexdigest(),
                log_sha256=hashlib.sha256((Path(output)/'face-sampling.jsonl').read_bytes()).hexdigest())
        if metadata.get('face_skin_diagnostic'):
            summary['face_skin_diagnostic']=dict(finalized_windows=engine.face_skin_windows,
                candidate_windows=engine.face_skin_candidates,applied_to_primary=engine.primary_source=='face-skin')
        if sampler.background_roi is not None:
            summary['background_reference']=dict(roi=list(sampler.background_roi),sample_status_counts=background_counts,
                                                  applied_to_estimates=False)
        if tracking_diagnostics:
            summary['tracking_diagnostics']=dict(file='tracking.jsonl',sample_status_counts=tracking_counts,
                applied_to_estimates=False,samples_sha256=hashlib.sha256((Path(output)/'samples.jsonl').read_bytes()).hexdigest(),
                log_sha256=hashlib.sha256((Path(output)/'tracking.jsonl').read_bytes()).hexdigest())
        emit(summary)
    (Path(output)/'stream-summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    return summary
