/** Camera-only rhythm estimation. Timestamps are seconds, and no expected BPM enters. */
const FS = 24;
const EARLY_SECONDS = 5.05;
const MAX_GAP = .30;
const BANDS = [42, 185];
const med = input => {
  const numbers = [...input].sort((a, b) => a-b);
  const mid = Math.floor(numbers.length/2);
  return (numbers[mid] + numbers[Math.floor((numbers.length-1)/2)])/2;
};
const mean = input => input.reduce((sum, value) => sum+value, 0)/input.length;

function resample(samples) {
  const first = samples[0].at;
  const length = Math.floor((samples.at(-1).at-first)*FS)+1;
  const regions = [[], [], [], []];
  let index = 0;
  for (let tick = 0; tick < length; tick++) {
    const at = first + tick/FS;
    while (index+1 < samples.length-1 && samples[index+1].at < at) index++;
    const a = samples[index], b = samples[index+1], weight = (at-a.at)/(b.at-a.at);
    for (let i=0; i<4; i++) {
      const rgbA = i === 3 ? a.face : a.rgb[i];
      const rgbB = i === 3 ? b.face : b.rgb[i];
      regions[i].push(rgbA && rgbB ? rgbA.map((v,k) => v+(rgbB[k]-v)*weight) : null);
    }
  }
  return regions;
}

function pos(rgb) {
  const length = Math.round(1.6*FS);
  const wave = new Float64Array(rgb.length);
  const weights = new Uint16Array(rgb.length);
  for (let start=0; start+length<=rgb.length; start++) {
    const patch = rgb.slice(start,start+length);
    const r = mean(patch.map(c => c[0])), g = mean(patch.map(c => c[1])), b = mean(patch.map(c => c[2]));
    if (Math.min(r,g,b) < 1) continue;
    const x = patch.map(c => c[1]/g-c[2]/b);
    const y = patch.map(c => c[1]/g+c[2]/b-2*c[0]/r);
    const sx = mean(x.map(v => v*v)), sy = mean(y.map(v => v*v));
    const scale = Math.sqrt(sx/Math.max(sy,1e-16));
    for (let k=0; k<length; k++) {
      wave[start+k] += x[k]+scale*y[k];
      weights[start+k]++;
    }
  }
  return wave.map((v,i) => v/Math.max(1,weights[i]));
}

function spectrum(wave) {
  // Remove linear drift before measuring the Hann-windowed energy in the pulse band.
  const mid = (wave.length-1)/2, center = mean(wave);
  let numerator = 0, denominator = 0;
  for (let i=0; i<wave.length; i++) {
    numerator += (i-mid)*(wave[i]-center);
    denominator += (i-mid)**2;
  }
  const slope = numerator/denominator;
  const tapered = wave.map((v,i) => (v-center-slope*(i-mid)) * (.5-.5*Math.cos(2*Math.PI*i/(wave.length-1))));
  if (mean(tapered.map(v => v*v)) < 1e-9) return null;
  const power = [];
  for (let bpm=BANDS[0]; bpm<=BANDS[1]; bpm++) {
    const angle = 2*Math.PI*bpm/(60*FS), c = Math.cos(angle), s = Math.sin(angle);
    let real = 0, imag = 0, cos = 1, sin = 0;
    for (const value of tapered) {
      real += value*cos;
      imag += value*sin;
      [cos, sin] = [cos*c-sin*s, sin*c+cos*s];
    }
    power.push(real*real+imag*imag);
  }
  const peak = power.indexOf(Math.max(...power));
  if (peak === 0 || peak === power.length-1) return null;
  const bpm = BANDS[0]+peak;
  const total = power.reduce((sum,x) => sum+x, 0);
  const near = power.reduce((sum,x,i) => sum+(Math.abs(i-peak)<=9 ? x : 0), 0);
  const rival = Math.max(...power.filter((_,i) => Math.abs(i-peak)>15));
  return { bpm, score: near/total, rival: rival/power[peak] };
}

function strong(candidate, threshold, rivalLimit) {
  return candidate && candidate.score >= threshold && candidate.rival <= rivalLimit;
}

function near(a,b,tolerance) {
  return a && b && Math.abs(a.bpm-b.bpm) <= tolerance;
}

function greenWave(rgb) {
  const average = mean(rgb.map(color => color[1]));
  return rgb.map(color => color[1]/Math.max(1,average)-1);
}

export function estimate(samples, early, { allowPreliminary = false } = {}) {
  if (samples.length < 20 || samples.at(-1).at-samples[0].at < (early ? EARLY_SECONDS : 9.75)) return null;
  const channels = resample(samples);
  const candidates = channels.slice(0,3).map(rgb => rgb.every(Boolean) ? spectrum(pos(rgb)) : null);
  const face = channels[3];
  const whole = face.every(Boolean) ? spectrum(pos(face)) : null;
  const green = face.every(Boolean) ? spectrum(greenWave(face)) : null;
  const eligible = candidates.filter(candidate => strong(candidate,early ? .43 : .35,early ? .60 : .80));
  const backedBy = (candidate,tolerance) => eligible.filter(other => near(candidate,other,tolerance));
  const regional = eligible.reduce((best,candidate) => {
    const support = backedBy(candidate,early ? 7 : 8);
    return support.length > best.length ? support : best;
  },[]);
  const greenConflicts = candidate => strong(green,.52,.58) && !near(candidate,green,7);

  // A clean larger-face estimate can survive an independently noisy region.
  // Early readings require either a regional vote or green corroboration.
  if (strong(whole,early ? .47 : .35,early ? .62 : .80)) {
    const votes = backedBy(whole,early ? 7 : 8);
    const corroborated = votes.length > 0 ||
      (eligible.length < 2 && strong(green,.45,.65) && near(whole,green,6));
    if ((!early || corroborated) && (!greenConflicts(whole) || votes.length >= 2)) {
      return {bpm:whole.bpm,confidence:Math.round(100*whole.score)};
    }
  }
  if (regional.length < 2) {
    if (!allowPreliminary || !strong(whole,.27,.93) || greenConflicts(whole)) return null;
    const votes = backedBy(whole,10);
    if (eligible.length >= 2 && votes.length === 0) return null;
    return {bpm:whole.bpm,confidence:Math.round(100*whole.score),preliminary:true};
  }
  const bpm = med(regional.map(c => c.bpm));
  if (greenConflicts({bpm}) && regional.length < 3) return null;
  const quality = mean(regional.map(c => c.score)) * (regional.length/3)**.5;
  return { bpm, confidence: Math.round(100*quality) };
}

const PROGRESS_STAGES = [[0,0],[.95,66],[1.75,73],[2.75,85],[3.65,89],[5.65,99]];
const FIRST_READING_SECONDS = 5.75;
const LARGE_CHANGE_BPM = 8;
const AGREEMENT_BPM = 5;
const LARGE_CHANGE_CONFIRM_SECONDS = 3.5;

/** Require a brief open–closed–open change in both eyes before publishing. */
export class BlinkCheck {
  constructor() {
    this.lastFace = -Infinity;
    this.open = null;
    this.closedAt = null;
    this.seen = false;
  }

  observe(at, eyes) {
    if (at-this.lastFace > .5) {
      this.open = this.closedAt = null;
      this.seen = false;
    }
    if (!eyes?.every(Number.isFinite)) return this.seen;
    this.lastFace = at;
    if (this.seen) return true;

    if (this.closedAt !== null && at-this.closedAt > .8) this.open = this.closedAt = null;
    if (!this.open) {
      if (eyes.every(value => value >= .14)) this.open = eyes;
      return false;
    }
    const reopened = eyes.every((value,i) => value >= .82*this.open[i]);
    if (this.closedAt !== null) {
      if (reopened) {
        this.seen = at-this.closedAt >= .03;
        this.closedAt = null;
      }
    } else if (eyes.every((value,i) => value <= .68*this.open[i])) {
      this.closedAt = at;
    } else if (reopened) {
      this.open = eyes.map((value,i) => Math.max(value,this.open[i]));
    }
    return this.seen;
  }
}

export function progressAt(seconds) {
  for (let i=1; i<PROGRESS_STAGES.length; i++) {
    const [end,target] = PROGRESS_STAGES[i];
    if (seconds >= end) continue;
    const [start,base] = PROGRESS_STAGES[i-1];
    const time = Math.max(0,(seconds-start)/(end-start));
    return Math.floor(base+(target-base)*(time*time*(3-2*time)));
  }
  return 99;
}

export function displayConfidence(quality) {
  return quality === null ? null : Math.min(100,Math.round(100*quality/75));
}

/** A display-only meter that preserves its last usable reference during signal loss. */
export class ConfidenceDisplay {
  constructor() {
    this.value = null;
    this.lastEvaluation = -Infinity;
    this.missing = false;
    this.weak = false;
  }

  update(quality, evaluation) {
    const target = displayConfidence(quality);
    if (target === null) {
      if (this.value !== null && !this.missing) this.value = Math.max(1,this.value-6);
      this.missing = true;
      this.weak = this.value !== null;
      return;
    }
    if (this.lastEvaluation === evaluation && !this.missing) return;
    this.lastEvaluation = evaluation;
    this.missing = false;
    const previous = this.value;
    this.weak = target < 55 || (previous !== null && target < previous-4);
    this.value = Math.max(1,target,previous === null ? 0 : previous-6);
  }
}

export class Scan {
  constructor() {
    this.samples = [];
    this.previous = null;
    this.pendingChange = null;
    this.fresh = [];
    this.display = null;
    this.provisional = false;
    this.confidence = null;
    this.lastEvaluation = -Infinity;
    this.lastAccepted = -Infinity;
  }

  interrupt() {
    this.samples = [];
    this.previous = null;
    this.pendingChange = null;
    this.confidence = null;
  }

  push(at, rgb, face = null, { canPublish = true } = {}) {
    if (!rgb) {
      this.confidence = null;
      if (this.samples.length && at-this.samples.at(-1).at > MAX_GAP) this.interrupt();
      return;
    }
    if (this.samples.length && at-this.samples.at(-1).at>MAX_GAP) this.interrupt();
    this.samples.push({at,rgb,face});
    while (at-this.samples[0].at > 12) this.samples.shift();
    const elapsed = at-this.samples[0].at;
    const early = elapsed < 9.75;
    if (at-this.lastEvaluation < (early ? .23 : .48)) return;
    this.lastEvaluation = at;
    const tail = early ? this.samples.filter(s => at-s.at <= 6.25) : this.samples;
    const ready = canPublish && elapsed >= FIRST_READING_SECONDS;
    const firstReading = ready && this.display === null;
    const reading = estimate(tail, early, {allowPreliminary:firstReading});
    const candidate = reading?.preliminary ? null : reading;
    this.confidence = canPublish ? reading?.confidence ?? null : null;
    const largeChange = this.display !== null && !this.provisional && candidate &&
      Math.abs(candidate.bpm-this.display) >= LARGE_CHANGE_BPM;
    if (!largeChange) this.pendingChange = null;
    else if (!this.pendingChange || this.pendingChange.early !== early ||
        Math.abs(candidate.bpm-this.pendingChange.bpm) > AGREEMENT_BPM) {
      this.pendingChange = {at,bpm:candidate.bpm,early};
    }
    // Adjacent checks overlap heavily. Require a large change to persist before
    // replacing the confirmed reading and starting a median at the new rate.
    if (ready && candidate && this.previous && this.previous.early === early &&
        Math.abs(candidate.bpm-this.previous.bpm) <= AGREEMENT_BPM &&
        (!largeChange || at-this.pendingChange.at >= LARGE_CHANGE_CONFIRM_SECONDS) &&
        at-this.lastAccepted >= 1.8) {
      this.fresh = largeChange ? [] : this.fresh.filter(value => at-value.at<=6).slice(-2);
      this.fresh.push({at,bpm:candidate.bpm});
      this.display = Math.round(med(this.fresh.map(value => value.bpm)));
      this.lastAccepted = at;
      this.provisional = false;
      this.pendingChange = null;
    } else if (firstReading && reading) {
      this.display = Math.round(reading.bpm);
      this.provisional = true;
    }
    this.previous = candidate && { ...candidate, early };
  }

  progress() {
    if (this.display !== null) return 100;
    if (this.samples.length === 0) return 0;
    return progressAt(this.samples.at(-1).at-this.samples[0].at);
  }

  get checkingSignal() {
    return this.display === null && this.samples.length > 0 &&
      this.lastEvaluation-this.samples[0].at >= FIRST_READING_SECONDS;
  }
}
