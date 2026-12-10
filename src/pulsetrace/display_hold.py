"""Smooth fresh display estimates and briefly retain them across signal gaps."""
from collections import deque
from copy import deepcopy
import math
from statistics import median


class HoldLastEstimate:
    smoothing_seconds = 6.
    smoothing_windows = 3
    allowed_reasons = ('spectral_rejection', 'method_disagreement')

    def __init__(self, max_age_seconds=6., *, confirmation_step=None, smooth_readings=False):
        if (isinstance(max_age_seconds,bool) or not math.isfinite(max_age_seconds)
                or not 0<=max_age_seconds<=12):
            raise ValueError('Hold time must be between 0 and 12 seconds')
        self.max_age_seconds=float(max_age_seconds)
        self.confirmation_step = confirmation_step
        self.smoothing_history = deque(maxlen=self.smoothing_windows) if smooth_readings else None
        self.previous_candidate = None
        self.confirmed = False
        self.session=None
        self.seen_start=None
        self.accepted=None

    def configuration(self):
        return dict(max_age_seconds=self.max_age_seconds,
            age_basis='Source-time observation of the last accepted window',
            allowed_reasons=list(self.allowed_reasons),
            scope='Presentation only; current session only; measurement decisions and counts unchanged')

    def update(self, state, now):
        if not math.isfinite(now):raise ValueError('Display time must be finite')
        history = self.smoothing_history
        if not self.max_age_seconds and self.confirmation_step is None and history is None:
            return state
        if state['session']!=self.session:
            self.session=state['session']
            self.accepted=None
            self.seen_start=None
            self.previous_candidate = None
            self.confirmed = False
            if history is not None:
                history.clear()
        row=state.get('latest_window')
        prior_start = self.seen_start
        fresh=False
        if row is not None and row['session']==self.session:
            fresh=self.seen_start is None or row['start_s']>self.seen_start
            if fresh:self.seen_start=row['start_s']

        status=state['status']
        pending = False
        if self.confirmation_step is not None:
            if status != 'estimate':
                self.previous_candidate = None
                self.confirmed = False
            elif fresh:
                adjacent = prior_start is not None and math.isclose(
                    row['start_s'] - prior_start, self.confirmation_step, abs_tol=1e-6)
                self.confirmed = (adjacent and self.previous_candidate is not None
                                  and abs(state['bpm'] - self.previous_candidate) <= 5)
                self.previous_candidate = state['bpm']
            if status == 'estimate' and not self.confirmed:
                pending = True
                status = 'uncertain'
                state = dict(state, status=status, bpm=None, awaiting_confirmation=True)
                if 'signal_quality' in state:
                    state['signal_quality'] = dict(state['signal_quality'], percent=None)
        if status not in ('estimate','unavailable','uncertain'):
            # Face loss, capture stalls, resets and preparation invalidate the
            # cache. A repeat of an old window cannot revive it.
            self.accepted=None
            if history is not None:
                history.clear()
            return state
        if status=='estimate':
            if fresh and state['bpm'] is not None and row['observed_at_s']<=now:
                self.accepted={k:deepcopy(row[k]) for k in
                    ('session','start_s','end_s','observed_at_s','analysis_start_s','analysis_end_s')}
                self.accepted['bpm'] = state['bpm']
                if history is not None:
                    observed = row['observed_at_s']
                    while history and observed-history[0][0] > self.smoothing_seconds:
                        history.popleft()
                    history.append((observed, state['bpm']))
                    self.accepted['bpm'] = median(bpm for _, bpm in history)
            if history is not None and self.accepted is not None and row is not None:
                if row['session'] == self.session and row['start_s'] == self.accepted['start_s']:
                    return dict(state, bpm=self.accepted['bpm'], measurement_bpm=state['bpm'],
                                display_median_windows=len(history))
            return state
        if row is None or (not pending and row.get('unavailable_reason') not in self.allowed_reasons):
            self.accepted=None
            if history is not None:
                history.clear()
            return state
        if self.accepted is None:return state
        age=now-self.accepted['observed_at_s']
        if not 0<=age<self.max_age_seconds:
            self.accepted=None
            return state
        return dict(state,status='retained',bpm=self.accepted['bpm'],
            measurement_status=status,measurement_bpm=state['bpm'],
            held_estimate=dict(source_window=deepcopy(self.accepted),age_seconds=age,
                expires_at_s=self.accepted['observed_at_s']+self.max_age_seconds))
