/** Camera-only rhythm estimation. Timestamps are seconds, and no expected BPM enters. */
const FS = 24;
const EARLY_SECONDS = 5.65;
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
  const regions = [[], [], []];
  let index = 0;
  for (let tick = 0; tick < length; tick++) {
    const at = first + tick/FS;
    while (index+1 < samples.length-1 && samples[index+1].at < at) index++;
    const a = samples[index], b = samples[index+1], weight = (at-a.at)/(b.at-a.at);
    for (let i=0; i<3; i++) {
      regions[i].push(a.rgb[i].map((channel, k) => channel+(b.rgb[i][k]-channel)*weight));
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

export function estimate(samples, early) {
  if (samples.length < 20 || samples.at(-1).at-samples[0].at < (early ? EARLY_SECONDS : 9.75)) return null;
  const candidates = resample(samples).map(rgb => spectrum(pos(rgb))).filter(Boolean);
  if (candidates.length < (early ? 3 : 2)) return null;
  const center = med(candidates.map(c => c.bpm));
  const supported = candidates.filter(c => Math.abs(c.bpm-center)<= (early ? 6 : 8) &&
      c.score >= (early ? .52 : .35) && c.rival <= (early ? .55 : .80));
  if (supported.length < (early ? 3 : 2)) return null;
  const quality = mean(supported.map(c => c.score)) * (supported.length/3)**.5;
  return { bpm: med(supported.map(c => c.bpm)), confidence: Math.round(100*quality) };
}

export class Scan {
  constructor() {
    this.samples = [];
    this.previous = null;
    this.fresh = [];
    this.display = null;
    this.confidence = null;
    this.lastEvaluation = -Infinity;
    this.lastAccepted = -Infinity;
  }

  interrupt() {
    this.samples = [];
    this.previous = null;
    this.confidence = null;
  }

  push(at, rgb) {
    if (!rgb) {
      this.interrupt();
      return;
    }
    if (this.samples.length && at-this.samples.at(-1).at>MAX_GAP) this.interrupt();
    this.samples.push({at,rgb});
    while (at-this.samples[0].at > 12) this.samples.shift();
    const early = at-this.samples[0].at < 9.75;
    if (at-this.lastEvaluation < (early ? .29 : .48)) return;
    this.lastEvaluation = at;
    const tail = early ? this.samples.filter(s => at-s.at <= 6.25) : this.samples;
    const candidate = estimate(tail, early);
    this.confidence = candidate?.confidence ?? null;
    if (candidate && this.previous && this.previous.early === early &&
        Math.abs(candidate.bpm-this.previous.bpm)<=5 &&
        at-this.lastAccepted >= 1.8) {
      this.fresh = this.fresh.filter(value => at-value.at<=6).slice(-2);
      this.fresh.push({at,bpm:candidate.bpm});
      this.display = Math.round(med(this.fresh.map(value => value.bpm)));
      this.lastAccepted = at;
    }
    this.previous = candidate && { ...candidate, early };
  }

  progress() {
    if (this.display !== null) return 100;
    if (this.samples.length === 0) return 0;
    const time = this.samples.at(-1).at-this.samples[0].at;
    // Fast initial motion with a hard stop below completion until a valid reading.
    const stage = Math.min(1,time/6);
    return Math.floor(Math.min(96, 91*(1-(1-stage)**2.1) + Math.max(0,time-6)));
  }
}
