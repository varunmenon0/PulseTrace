"""Bounded rolling-window pulse engine with explicit motion look-ahead.

Final readings describe complete recorded support, not instantaneous pulse.
The engine owns its samples and keeps no recording or growing result history.
"""
from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import json

import numpy as np

from .regional_quality import build_regional_comparison
from .regions import REGIONS
from .sampling import samples_to_extraction
from .agreement import agreement_withheld_reason, method_agreement, METHOD_AGREEMENT_TOLERANCE_BPM, ACTIVE_AGREEMENT_POLICIES


@dataclass(frozen=True)
class Reading:
    session: int
    start_s: float
    end_s: float
    available_at_s: float
    observed_at_s: float
    analysis_start_s: float | None
    analysis_end_s: float | None
    bpm: float | None
    status: str
    unavailable_reason: str | None
    support: tuple
    quality_json: str = '{}'

    def to_dict(self):
        result = asdict(self)
        result['quality'] = json.loads(result.pop('quality_json'))
        check = result['quality'].get('method_agreement')
        stability = result['quality'].get('live_stability')
        if check is not None or stability is not None:
            reasons = []
            if stability is not None and stability['withheld']:
                reasons.append(stability['reason'])
            agreement_reason = agreement_withheld_reason(check)
            if agreement_reason is not None:
                reasons.append(agreement_reason)
            withheld = self.status == 'estimate' and bool(reasons)
            result['raw_bpm'] = self.bpm
            result['raw_status'] = self.status
            result['raw_unavailable_reason'] = self.unavailable_reason
            result['display_status'] = 'uncertain' if withheld else self.status
            result['display_bpm'] = None if withheld else self.bpm
            result['status'] = result['display_status']
            result['bpm'] = result['display_bpm']
            if withheld:
                result['unavailable_reason'] = reasons[0]
            if stability is not None:
                result['withheld_reasons'] = reasons if withheld else []
        fallback = result['quality'].get('contour_fallback')
        if fallback is not None and fallback['status'] == 'accepted':
            result.update(raw_bpm=self.bpm, raw_status=self.status, raw_unavailable_reason=self.unavailable_reason,
                          status='estimate', bpm=fallback['bpm'], unavailable_reason=None,
                          display_status='estimate', display_bpm=fallback['bpm'],
                          measurement_source='contour_fallback')
        return {"type": "window", **result}


class PulseStream:
    window_seconds = 12.
    step_seconds = 6.
    lookahead_seconds = .5
    max_gap = .25

    def __init__(self, *, method="pos", consensus="patch", window_policy="continuous", max_samples=10000,
                 agreement_policy='off', min_peak_fraction=.35,primary_source='patches', stability_policy='off',
                 comparison_diagnostics=None, step_seconds=6., contour_fallback=False):
        if method not in ('pos', 'green') or consensus not in ('patch', 'zone') or window_policy not in ('full', 'continuous'):
            raise ValueError("Unknown stream configuration")
        if not isinstance(max_samples, int) or isinstance(max_samples, bool) or max_samples < 2:
            raise ValueError("max_samples must be an integer >=2")
        if agreement_policy not in ('off', *ACTIVE_AGREEMENT_POLICIES):
            raise ValueError('Unknown agreement policy')
        if primary_source not in ('patches','face-skin'):
            raise ValueError('Unknown primary source')
        if primary_source=='face-skin' and method!='pos':
            raise ValueError('The face-skin primary source requires --method pos')
        if agreement_policy=='require' and primary_source!='face-skin':
            raise ValueError('Required agreement needs --primary-source face-skin')
        if agreement_policy == 'regional-tiebreak' and (primary_source != 'face-skin' or window_policy != 'continuous'):
            raise ValueError('Regional tiebreak requires face-skin primary and continuous windows')
        if stability_policy not in ('off', 'flag'):
            raise ValueError('Unknown stability policy')
        if stability_policy == 'flag' and primary_source != 'face-skin':
            raise ValueError('The stability policy requires --primary-source face-skin')
        if isinstance(step_seconds,bool) or step_seconds not in (2.,6.):
            raise ValueError('Stream update interval must be 2 or 6 seconds')
        if contour_fallback and (primary_source != 'face-skin' or window_policy != 'continuous'
                                 or stability_policy != 'off'):
            raise ValueError('Contour fallback requires face-skin primary, continuous windows and stability off')
        from .contour_fallback import ContourFallback
        self.contour_fallback = ContourFallback() if contour_fallback else None
        self.contour_recovered_windows = 0
        self.step_seconds=float(step_seconds)
        self.stability_policy = stability_policy
        from .live_stability import StabilityGuard
        self.stability = StabilityGuard(max_samples) if stability_policy == 'flag' else None
        self.primary_source=primary_source
        self.comparison_diagnostics = primary_source=='patches' if comparison_diagnostics is None else comparison_diagnostics
        self.method, self.consensus, self.window_policy = method, consensus, window_policy
        self.agreement_policy = agreement_policy
        if isinstance(min_peak_fraction,(bool,np.bool_)) or not np.isfinite(min_peak_fraction) or not 0<=min_peak_fraction<=1:
            raise ValueError('min_peak_fraction must be a finite fraction from 0 to 1')
        self.min_peak_fraction=float(min_peak_fraction)
        self.max_samples = max_samples
        self.samples = deque()
        self.latest = None
        self.last_time = None
        self.origin = None
        self.effective_step = self.step_seconds
        self.window_index = 0
        self.session = 0
        self.resets = 0
        self.last_reset_reason = None
        self.finalized_windows = 0
        self.estimated_windows = 0
        self.uncertain_windows = 0
        self.face_skin_windows=0
        self.face_skin_candidates=0
        self.face_available = False

    def reset(self, reason="session_reset"):
        self.samples.clear()
        if self.contour_fallback is not None:
            self.contour_fallback.history.clear()
        self.latest, self.origin = None, None
        self.window_index = 0
        self.session += 1
        self.resets += 1
        self.last_reset_reason = reason
        self.face_available = False
        if self.stability is not None:
            from .live_stability import StabilityGuard
            self.stability = StabilityGuard(self.max_samples)

    @property
    def next_start(self):
        return None if self.origin is None else self.origin+self.window_index*self.effective_step

    def push(self, sample):
        t = sample.time
        if self.contour_fallback is not None and np.shape(sample.contour_rgb) != (len(REGIONS), 3):
            raise ValueError('Contour fallback requires archived contour RGB for every sample')
        if not np.isfinite(t) or (self.last_time is not None and t <= self.last_time):
            raise ValueError("Stream timestamps must be finite and strictly increasing")
        # Validate the schema before changing state; missing samples use NaNs/zero counts.
        for n in REGIONS:
            if np.shape(sample.rgb[n]) != (3,) or np.shape(sample.geometry[n]) != (5,):
                raise ValueError("Invalid regional sample shape")
            if not np.isfinite(sample.pixels[n]) or sample.pixels[n] < 0:
                raise ValueError("Invalid sampled area")
        from .patches import PATCHES
        for n in PATCHES:
            if np.shape(sample.patch_rgb[n]) != (3,):
                raise ValueError("Streaming requires twelve-patch samples")
        if sample.reset_reason is not None:
            self.reset(sample.reset_reason)
        elif self.last_time is not None and t-self.last_time > self.max_gap:
            self.reset('timestamp_gap')
        if len(self.samples) >= self.max_samples:
            self.reset('buffer_capacity')
        if self.origin is None:
            self.origin = t
            # Match NumPy arange's effective step in the historical batch schedule.
            self.effective_step = (t+self.step_seconds)-t
        self.last_time = t
        self.samples.append(deepcopy(sample))
        self.face_available = sum(sample.pixels[n] > 0 and np.isfinite(sample.rgb[n]).all()
                                  and (sample.rgb[n] > 0).all() for n in REGIONS) >= 2
        if self.primary_source=='face-skin':
            self.face_available=self.face_available and sample.face_skin is not None and sample.face_skin['status']=='available'
        if self.stability is not None:
            from .live_stability import observed_rgb
            self.stability.push(t, observed_rgb(sample))
            if not self.stability.image.stable:
                self.latest = None
        if not self.face_available:
            self.latest = None
            if self.contour_fallback is not None:
                self.contour_fallback.history.clear()
        readings = []
        while t+1e-9 >= self.next_start+self.window_seconds+self.lookahead_seconds:
            start = self.next_start
            if self.primary_source=='face-skin' and not self.comparison_diagnostics:
                from .regional_quality import select_window_support
                row, _ = select_window_support(samples_to_extraction(self.samples, include_patches=False), start,
                                               window_policy=self.window_policy)
            else:
                report = build_regional_comparison(samples_to_extraction(self.samples),
                    consensus_policy=self.consensus, window_policy=self.window_policy, window_starts=[start],
                    include_diagnostics=True,min_peak_fraction=self.min_peak_fraction)
                row = report['windows'][0]
            if self.primary_source=='face-skin' or any(s.face_skin is not None for s in self.samples):
                from .face_skin import compare_window
                row['quality']['face_skin_pos']=compare_window(self.samples,row,
                    min_peak_fraction=self.min_peak_fraction,window_policy=self.window_policy)
                self.face_skin_windows+=1
                self.face_skin_candidates+=row['quality']['face_skin_pos']['bpm'] is not None
                if self.primary_source=='face-skin' and self.agreement_policy in ACTIVE_AGREEMENT_POLICIES:
                    row['quality']['face_skin_green']=compare_window(self.samples,row,method='green',
                        min_peak_fraction=self.min_peak_fraction,window_policy=self.window_policy)
            if self.agreement_policy in ACTIVE_AGREEMENT_POLICIES:
                if self.primary_source=='face-skin':
                    pos=row['quality']['face_skin_pos']['bpm']
                    green=row['quality']['face_skin_green']['bpm']
                else:
                    pos = row['methods']['pos']['twelve_patches']['regional_gate']['bpm_candidate']
                    green = row['methods']['green']['twelve_patches']['regional_gate']['bpm_candidate']
                check = method_agreement(green,pos)
                row['quality']['method_agreement'] = dict(status=check['status'], difference_bpm=check['difference_bpm'],
                    policy=self.agreement_policy, tolerance_bpm=METHOD_AGREEMENT_TOLERANCE_BPM,
                    pos_bpm=pos, green_bpm=green, selected_method=self.method,
                    validation_status='Experimental presentation flag; agreement is not accuracy validation')
                if self.primary_source=='face-skin':row['quality']['method_agreement']['source']='face-skin'
                if self.agreement_policy == 'regional-tiebreak' and check['status'] == 'method_disagreement':
                    from .face_skin import regional_tiebreak
                    row['quality']['method_agreement']['regional_support'] = regional_tiebreak(
                        self.samples, row['quality'], pos)
            decision = dict(support=[])
            bpm, reason = None, None
            if self.primary_source=='patches' or self.comparison_diagnostics:
                decision = row['methods'][self.method]['twelve_patches']['regional_gate']
                bpm = decision['bpm_candidate']
                reason = None if bpm is not None else ('quality_exclusion' if sum(row['usable_regions'].values()) < 2
                                                      else 'insufficient_pulse_support')
            chosen = [s.time for s in self.samples if start <= s.time < start+self.window_seconds]
            analysis_start = row.get('analysis_start_s', chosen[0] if chosen else None)
            analysis_end = row.get('analysis_end_s', chosen[-1] if chosen else None)
            if self.primary_source=='face-skin':
                row['quality']['primary_source']='face-skin'
                if self.comparison_diagnostics:
                    row['quality']['patch_comparison']=dict(method=self.method,bpm=bpm,reason=reason,support=decision['support'])
                skin=row['quality']['face_skin_pos']
                bpm,reason=skin['bpm'],skin['reason']
                decision=dict(support=['face_skin'] if bpm is not None else [])
                analysis_start=skin.get('analysis_start_s',analysis_start)
                analysis_end=skin.get('analysis_end_s',analysis_end)
            if self.stability is not None:
                check = row['quality'].get('method_agreement', {})
                eligible = bpm is not None and agreement_withheld_reason(check) is None
                if self.window_policy == 'continuous':
                    a = row['quality'].get('selected_support_start_s')
                    b = row['quality'].get('selected_support_end_s')
                else:
                    a, b = (chosen[0], chosen[-1]) if chosen else (None, None)
                row['quality']['live_stability'] = self.stability.evaluate(
                    bpm, start, start+self.window_seconds, a, b, eligible=eligible)
            if self.contour_fallback is not None and self.face_available:
                check = row['quality'].get('method_agreement')
                fallback = self.contour_fallback.evaluate(
                    start+self.window_seconds, self.samples, row['quality'], bpm, reason,
                    bpm is not None and agreement_withheld_reason(check) is None)
                if fallback is not None:
                    row['quality']['contour_fallback'] = fallback
                    if fallback['status'] == 'accepted':
                        self.contour_recovered_windows += 1
            reading = Reading(self.session, start, start+self.window_seconds,
                start+self.window_seconds+self.lookahead_seconds, t, analysis_start, analysis_end,
                bpm, 'estimate' if bpm is not None else 'unavailable', reason, tuple(decision['support']),
                json.dumps(row['quality'], allow_nan=False))
            self.latest = reading
            readings.append(reading)
            self.finalized_windows += 1
            self.estimated_windows += bpm is not None
            self.uncertain_windows += reading.to_dict().get('display_status') == 'uncertain'
            self.window_index += 1
        if not self.face_available:
            self.latest = None
        # Keep pre-window motion context AND a predecessor for area-step detection.
        cutoff = self.next_start-self.lookahead_seconds-self.max_gap
        while len(self.samples) > 1 and self.samples[1].time < cutoff:
            self.samples.popleft()
        return readings

    def state(self, now=None):
        """Clear stale or face-lost readings, including when capture stops delivering."""
        row = None if self.latest is None else self.latest.to_dict()
        if self.last_time is None:
            status = 'measuring'
        elif now is not None and now-self.last_time > self.max_gap:
            status = 'capture_stalled'
        elif not self.face_available:
            status = 'waiting_for_face'
        elif self.stability is not None and not self.stability.image.stable:
            status = 'stabilizing'
        elif self.latest is None:
            status = 'measuring'
        else:
            status = row.get('display_status', self.latest.status)
        result=dict(status=status, bpm=row['bpm'] if status == 'estimate' else None,
                    session=self.session, buffered_samples=len(self.samples), resets=self.resets,
                    reset_reason=self.last_reset_reason,
                    next_available_at_s=None if self.next_start is None else self.next_start+12.5,
                    latest_window=row)
        if self.primary_source=='face-skin':result['primary_source']='face-skin'
        if self.step_seconds!=6.:result['update_seconds']=self.step_seconds
        if self.primary_source=='face-skin' and not self.comparison_diagnostics:
            from .face_skin import signal_quality
            result['signal_quality'] = signal_quality(row, status)
        if self.stability is not None:
            result['stability_policy'] = 'flag'
        return result
