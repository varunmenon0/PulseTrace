import test from 'node:test';
import assert from 'node:assert/strict';
import { BlinkCheck, Scan, estimate } from './signal.mjs';

function colors(at, rates) {
  return rates.map((rate,index) => {
    const pulse = Math.sin(2*Math.PI*rate*at/60 + index*.12);
    const light = .25*Math.sin(2*Math.PI*.17*at);
    return [165+1.1*pulse+light,121+2.5*pulse+light,92+.7*pulse+light];
  });
}

test('a static face cannot unlock a pulse-shaped color signal', () => {
  const blink = new BlinkCheck(), scan = new Scan();
  for (let i=0; i<450; i++) {
    const at = i/30;
    const canPublish = blink.observe(at,[.25,.26]);
    scan.push(at,colors(at,[72,72,72]),null,{canPublish});
  }
  assert.equal(scan.display,null);
  assert.equal(scan.confidence,null);
  assert.equal(scan.checkingSignal,true);
});

test('a brief blink permits the six-second reading and expires after a face gap', () => {
  const blink = new BlinkCheck(), scan = new Scan();
  for (let i=0; i<=190; i++) {
    const at = i/30;
    const eyes = i>=75 && i<=78 ? [.11,.12] : [.25,.26];
    const canPublish = blink.observe(at,eyes);
    scan.push(at,colors(at,[72,72,72]),null,{canPublish});
  }
  assert.equal(blink.seen,true);
  assert.ok(Math.abs(scan.display-72)<=3);
  assert.equal(blink.observe(7,null),false);
  assert.equal(blink.observe(7.04,[.25,.26]),false);
});

test('three clean regions can confirm a whole-number estimate around six seconds', () => {
  const scan = new Scan();
  let time;
  for (let i=0; i<=240; i++) {
    time = i/30;
    scan.push(time,colors(time,[72,72,72]));
    if (scan.display !== null) break;
    assert.ok(scan.progress()<100);
  }
  assert.ok(time>=5.6 && time<=6.5, `first result at ${time}`);
  assert.ok(Number.isInteger(scan.display));
  assert.ok(Math.abs(scan.display-72)<=3);
  assert.equal(scan.progress(),100);
  const value = scan.display;
  scan.push(time+.1,null);
  assert.equal(scan.display,value);
  assert.equal(scan.confidence,null);
});

test('a flat trace, conflicting regions and a camera interruption do not give an early result', () => {
  for (const rates of [[0,0,0],[61,84,105]]) {
    const frames = Array.from({length:182},(_,i) => ({at:i/30,rgb:colors(i/30,rates)}));
    assert.equal(estimate(frames,true),null);
  }
  const scan = new Scan();
  for (let i=0; i<200; i++) scan.push(i/30,colors(i/30,[0,0,0]));
  assert.equal(scan.display,null);
  assert.equal(scan.checkingSignal,true);
  scan.interrupt();
  assert.equal(scan.checkingSignal,false);
  for (let i=0; i<150; i++) scan.push(i/30,colors(i/30,[72,72,72]));
  assert.ok(scan.progress()>65);
  scan.push(8,colors(8,[72,72,72]));
  assert.equal(scan.progress(),0);
  assert.equal(scan.display,null);
});

test('holds the confirmed rate through a brief jump and accepts a sustained change', () => {
  const scan = new Scan();
  for (let i=0; i<=230; i++) scan.push(i/30,colors(i/30,[60,60,60]));
  assert.ok(Math.abs(scan.display-60)<=3);
  const held = scan.display, lastAccepted = scan.lastAccepted;
  scan.interrupt();
  for (let i=260; i<=485; i++) scan.push(i/30,colors(i/30,[110,110,110]));
  assert.ok(scan.pendingChange);
  assert.equal(scan.display,held);
  assert.equal(scan.lastAccepted,lastAccepted);
  scan.interrupt();
  assert.equal(scan.pendingChange,null);
  for (let i=530; i<=950; i++) scan.push(i/30,colors(i/30,[90,90,90]));
  assert.ok(Math.abs(scan.display-90)<=3);
});

test('progress changes pace and completes when a first reading arrives', async () => {
  const { progressAt, displayConfidence } = await import('./signal.mjs');
  assert.deepEqual([0,.95,1.75,2.75,3.65,5.65,5.7,7].map(progressAt),[0,66,73,85,89,99,99,99]);
  assert.deepEqual([null,0,60,75,92].map(displayConfidence),[null,0,80,100,100]);
  const scan=new Scan();
  for (let i=0;i<171;i++) scan.push(i/30,colors(i/30,[72,72,72]));
  assert.equal(scan.progress(),99);
  assert.equal(scan.display,null);
  for (let i=171;i<=190;i++) scan.push(i/30,colors(i/30,[72,72,72]));
  assert.equal(scan.progress(),100);
});

test('whole-face evidence can support an early reading despite one noisy region', () => {
  const scan=new Scan();
  for (let i=0;i<=190;i++) {
    const at=i/30;
    scan.push(at,colors(at,[72,72,110]),colors(at,[72,72,72])[0]);
  }
  assert.ok(Math.abs(scan.display-72)<=3);
  const blocked=new Scan();
  for (let i=0;i<=230;i++) {
    const at=i/30;
    blocked.push(at,colors(at,[61,90,115]),colors(at,[72,72,72])[0]);
  }
  assert.equal(blocked.display,null);
});

test('confidence dips once during a gap and changes gradually when quality falls', async () => {
  const { ConfidenceDisplay } = await import('./signal.mjs');
  const meter = new ConfidenceDisplay();
  meter.update(null,0);
  assert.equal(meter.value,null);
  meter.update(75,1);
  assert.equal(meter.value,100);
  meter.update(null,1);
  assert.equal(meter.value,94);
  assert.equal(meter.weak,true);
  meter.update(null,2);
  meter.update(null,3);
  assert.equal(meter.value,94);
  meter.update(48,4);
  assert.equal(meter.value,88);
  meter.update(48,4);
  assert.equal(meter.value,88);
  meter.update(75,5);
  assert.equal(meter.value,100);
  assert.equal(meter.weak,false);
});

test('an inconclusive first scan can show a labeled preliminary reading without seeding the median', () => {
  const scan = new Scan();
  for (let i=0; i<=190; i++) {
    const at=i/30, whole=colors(at,[72,72,72])[0];
    // No regional votes and a flat green channel leave only the whole-face peak.
    whole[1] = 121;
    scan.push(at, [null,null,null], whole);
  }
  assert.ok(Math.abs(scan.display-72)<=3);
  assert.equal(scan.provisional,true);
  assert.equal(scan.fresh.length,0);
  assert.equal(scan.progress(),100);
  assert.equal(scan.checkingSignal,false);
});
