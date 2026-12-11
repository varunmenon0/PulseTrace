import { BlinkCheck, Scan, ConfidenceDisplay } from './signal.mjs';

const byId = id => document.getElementById(id);
const video = byId('video'), canvas = byId('mesh'), viewport = byId('viewport');
const mesh = canvas.getContext('2d');
const pixels = document.createElement('canvas');
const pixelContext = pixels.getContext('2d', {willReadFrequently:true});
const action = byId('main-action'), closeCamera = byId('close-camera');
const status = byId('camera-state'), feedback = byId('feedback');
// MediaPipe face mesh indices for the forehead and two cheek regions.
const regions = [
  [69,108,151,337,299,296,336,9,107,66],
  [116,117,118,101,36,203,206,216,192,213,147,123],
  [345,346,347,330,266,423,426,436,433,376,352],
];
const eyes = [[33,133,160,144,158,153],[362,263,385,380,387,373]];
let detector, lines, oval, stream, phase = 'off', scan, frameId, useVideoCallback;
let lastTick, lastVideoTime, previousFace, lastHint, session = 0;
let confidenceDisplay = new ConfidenceDisplay();
let blinkCheck;

function updateHint(message, warn = false) {
  if (message !== lastHint) feedback.textContent = message;
  feedback.dataset.warn = String(warn);
  lastHint = message;
}

function setPhase(next) {
  phase = next;
  const labels = {off:['Enable camera','Camera off'], opening:['Opening camera…','Connecting'],
    ready:['Start recording','Camera ready'], measuring:['Stop recording','Measuring'],
    done:['Measure again','Camera ready']};
  [action.textContent, status.textContent] = labels[phase];
  action.disabled = phase === 'opening';
  status.dataset.active = String(['ready','measuring','done'].includes(phase));
  closeCamera.hidden = !stream;
}

function showBars() {
  const progress = scan?.progress() ?? 0, confidence = confidenceDisplay.value;
  const readout = byId('bpm');
  const value = String(scan?.display ?? '—');
  if (readout.value !== value) readout.value = value;
  byId('reading-title').textContent = scan?.provisional ? 'Early heart rate estimate' : 'Estimated heart rate';
  byId('scan-progress').hidden = progress === 100;
  const progressBar = byId('progress');
  const checking = scan?.checkingSignal;
  byId('progress-number').textContent = checking ? (blinkCheck?.seen ? 'Checking signal' : 'Waiting for blink') : `${progress}%`;
  if (scan?.checkingSignal) progressBar.removeAttribute('aria-valuenow');
  else progressBar.setAttribute('aria-valuenow', progress);
  progressBar.firstElementChild.style.width = `${progress}%`;
  byId('confidence-number').textContent = confidence === null ? '—' : `${confidence}%`;
  const meter = byId('confidence');
  meter.setAttribute('aria-valuenow',confidence ?? 0);
  meter.setAttribute('aria-valuetext',confidence === null ? 'Unavailable' :
    `${confidence}% recent signal clarity${confidenceDisplay.weak ? ', signal is weaker now' : ''}`);
  meter.firstElementChild.style.width = `${confidence ?? 0}%`;
}

async function loadTracker() {
  if (detector) return;
  const { FaceLandmarker, FilesetResolver } = await import('/vendor/vision_bundle.mjs');
  const files = await FilesetResolver.forVisionTasks('/vendor/wasm');
  const options = { runningMode:'VIDEO', numFaces:1, minFaceDetectionConfidence:.55,
    baseOptions:{modelAssetPath:'/model/face_landmarker.task'} };
  try {
    detector = await FaceLandmarker.createFromOptions(files, {
      ...options, baseOptions:{...options.baseOptions,delegate:'GPU'},
    });
  } catch {
    detector = await FaceLandmarker.createFromOptions(files, options);
  }
  lines = FaceLandmarker.FACE_LANDMARKS_TESSELATION;
  oval = FaceLandmarker.FACE_LANDMARKS_FACE_OVAL.map(edge => edge.start);
}

function stopCamera(message = 'Camera off. Enable it to measure again.') {
  ++session;
  if (frameId !== undefined) {
    if (useVideoCallback) video.cancelVideoFrameCallback(frameId);
    else cancelAnimationFrame(frameId);
    frameId = undefined;
  }
  if (stream) {
    stream.getTracks().forEach(track => track.stop());
    stream = undefined;
  }
  video.srcObject = null;
  video.hidden = canvas.hidden = true;
  byId('empty-camera').hidden = false;
  setPhase('off');
  updateHint(message);
}

async function openCamera() {
  const id = ++session;
  setPhase('opening');
  updateHint('Allow camera access when your browser asks.');
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      stopCamera('Open PulseTrace on HTTPS or localhost to use your camera.');
      return;
    }
    const granted = await navigator.mediaDevices.getUserMedia({audio:false,video:{
      facingMode:'user', width:{ideal:1280}, height:{ideal:720}, frameRate:{ideal:30,max:30},
    }});
    if (id !== session) { granted.getTracks().forEach(track => track.stop()); return; }
    stream = granted;
    closeCamera.hidden = false;
    granted.getVideoTracks()[0].addEventListener('ended', () => {
      if (id === session) stopCamera('Camera disconnected. Enable it again when ready.');
    });
    video.srcObject = granted;
    await video.play();
    if (id !== session) return;
    scan = null;
    confidenceDisplay = new ConfidenceDisplay();
    showBars();
    video.hidden = canvas.hidden = false;
    byId('empty-camera').hidden = true;
    updateHint('Loading face tracking…');
    await loadTracker();
    if (id !== session) return;
    setPhase('ready');
    updateHint('Center your face, then start recording.');
    lastTick = -Infinity;
    lastVideoTime = -1;
    previousFace = null;
    useVideoCallback = typeof video.requestVideoFrameCallback === 'function';
    schedule(id);
  } catch (error) {
    if (id !== session) return;
    const message = error.name === 'NotAllowedError'
      ? 'Camera access was denied. Allow it in your browser and try again.'
      : error.name === 'NotFoundError' ? 'No camera was found. Connect one and try again.'
      : error.name === 'NotReadableError' ? 'Camera is busy. Close other camera apps and try again.'
      : 'Couldn’t start face tracking. Check the local server and try again.';
    stopCamera(message);
    updateHint(message, true);
    console.error(error);
  }
}

function drawFace(points) {
  const {clientWidth:w, clientHeight:h} = viewport;
  const dpr = Math.min(2, devicePixelRatio);
  const width = Math.round(w*dpr), height = Math.round(h*dpr);
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  mesh.setTransform(dpr,0,0,dpr,0,0);
  mesh.clearRect(0,0,w,h);
  if (!points) return;
  // Match the video element's centered object-fit: cover crop.
  const scale = Math.max(w/video.videoWidth,h/video.videoHeight);
  const vw = video.videoWidth*scale, vh = video.videoHeight*scale;
  const x = (w-vw)/2, y = (h-vh)/2;
  // Extend the visible mesh toward the hairline along the face's own up axis.
  const crown = points[10], chin = points[152];
  const faceX = (crown.x-chin.x)*vw, faceY = (crown.y-chin.y)*vh;
  const lengthSquared = faceX*faceX+faceY*faceY;
  const overlay = points.map(point => {
    const px = point.x*vw, py = point.y*vh;
    const alongFace = ((point.x-chin.x)*vw*faceX+(point.y-chin.y)*vh*faceY)/(lengthSquared || 1);
    const upper = Math.max(0,Math.min(1,(alongFace-.70)/.30));
    const stretch = .11*upper*upper*(3-2*upper);
    return {
      x: x+Math.max(0,Math.min(vw,px+faceX*stretch)),
      y: y+Math.max(0,Math.min(vh,py+faceY*stretch)),
    };
  });
  mesh.beginPath();
  for (const {start,end} of lines) {
    const a = overlay[start], b = overlay[end];
    mesh.moveTo(a.x,a.y);
    mesh.lineTo(b.x,b.y);
  }
  mesh.strokeStyle = phase === 'measuring' ? '#ff6899a0' : '#ff9abb7a';
  mesh.lineWidth = phase === 'measuring' ? .65 : .5;
  mesh.shadowColor = '#f62571';
  mesh.shadowBlur = phase === 'measuring' ? 5 : 2;
  mesh.stroke();
  mesh.shadowBlur = 0;
}

function inside(x,y,polygon) {
  let result = false;
  for (let i=0,j=polygon.length-1; i<polygon.length; j=i++) {
    const [ax,ay]=polygon[i], [bx,by]=polygon[j];
    if ((ay>y)!==(by>y) && x<(bx-ax)*(y-ay)/(by-ay)+ax) result = !result;
  }
  return result;
}

function sampleFace(points) {
  const w=240, h=Math.round(w*video.videoHeight/video.videoWidth);
  if (pixels.width !== w) pixels.width = w;
  if (pixels.height !== h) pixels.height = h;
  pixelContext.drawImage(video,0,0,w,h);
  const {data} = pixelContext.getImageData(0,0,w,h);
  let light = 0, count = 0;
  for (let i=0; i<data.length; i+=64) {
    light += .299*data[i]+.587*data[i+1]+.114*data[i+2];
    count++;
  }
  if (!points) return { rgb:null, light:light/count };
  const holes = [[33,133,159,145],[362,263,386,374],[61,291,0,17]].map(indices => {
    const corners = indices.map(i => points[i]);
    const x = corners.map(p => p.x*w), y = corners.map(p => p.y*h);
    return [Math.min(...x)-2,Math.max(...x)+2,Math.min(...y)-2,Math.max(...y)+2];
  });
  function samplePolygon(indices, exclude=[], stride=1) {
    const polygon = indices.map(index => [points[index].x*w,points[index].y*h]);
    const x0 = Math.max(0,Math.floor(Math.min(...polygon.map(p => p[0]))));
    const y0 = Math.max(0,Math.floor(Math.min(...polygon.map(p => p[1]))));
    const x1 = Math.min(w-1,Math.ceil(Math.max(...polygon.map(p => p[0]))));
    const y1 = Math.min(h-1,Math.ceil(Math.max(...polygon.map(p => p[1]))));
    const sum = [0,0,0];
    let usable = 0;
    for (let y=y0; y<=y1; y+=stride) for (let x=x0; x<=x1; x+=stride) {
      if (!inside(x+.5,y+.5,polygon) || exclude.some(([l,r,t,b]) => x>=l && x<=r && y>=t && y<=b)) continue;
      const at = 4*(y*w+x), r=data[at], g=data[at+1], b=data[at+2];
      if (Math.max(r,g,b)>251 || Math.min(r,g,b)<5) continue;
      sum[0]+=r; sum[1]+=g; sum[2]+=b; usable++;
    }
    return usable >= 10 ? sum.map(value => value/usable) : null;
  }
  return {rgb:regions.map(region => samplePolygon(region)),face:samplePolygon(oval,holes,2),light:light/count};
}

function conditions(points, sample) {
  if (!points) {
    previousFace = null;
    return sample.light < 22 ? 'Camera may be blocked or too dark. Check the lens and lighting.'
      : 'Center your face in the camera.';
  }
  const nose=points[1], span=Math.hypot(points[33].x-points[263].x, points[33].y-points[263].y);
  const move = previousFace && Math.hypot(nose.x-previousFace.x,nose.y-previousFace.y)/Math.max(span,.08);
  previousFace = nose;
  if (sample.light < 29) return 'Poor lighting. Add soft light in front of you.';
  if (nose.x < .22 || nose.x > .78 || nose.y < .23 || nose.y > .77) return 'Keep your face centered.';
  if (span < .10) return 'Move a little closer to the camera.';
  if (move > .05) return 'Shaky video. Hold still and face the camera.';
  const [forehead,left,right] = sample.rgb.map(rgb => rgb && (.299*rgb[0]+.587*rgb[1]+.114*rgb[2]));
  if (left && right && (!forehead || forehead < .54*Math.min(left,right))) {
    return 'Forehead may be covered. Clear hair or headwear.';
  }
  if (!forehead || !left || !right) return 'Weak video signal. Keep your face clear and evenly lit.';
  if (Math.min(left,right)<.57*Math.max(left,right)) return 'Try more even light on both cheeks.';
  return '';
}

function eyeOpenness(points) {
  const distance = (a,b) => Math.hypot(
    (points[a].x-points[b].x)*video.videoWidth,
    (points[a].y-points[b].y)*video.videoHeight,
  );
  return eyes.map(([cornerA,cornerB,upperA,lowerA,upperB,lowerB]) =>
    (distance(upperA,lowerA)+distance(upperB,lowerB))/(2*distance(cornerA,cornerB)));
}

function schedule(id) {
  const callback = (now, metadata) => tick(id, now, metadata);
  frameId = useVideoCallback ? video.requestVideoFrameCallback(callback) : requestAnimationFrame(callback);
}

function tick(id, now, metadata) {
  if (id !== session || !stream) return;
  schedule(id);
  if (video.readyState < 2 || now-lastTick < 28 || video.currentTime === lastVideoTime || document.hidden) return;
  lastTick = now;
  lastVideoTime = video.currentTime;
  let points, captured, reason;
  try {
    points = detector.detectForVideo(video, now).faceLandmarks[0];
    drawFace(points);
    if (phase === 'done') return;
    captured = sampleFace(points);
    reason = conditions(points, captured);
  } catch (error) {
    stopCamera('Face tracking stopped. Enable the camera to try again.');
    updateHint('Face tracking stopped. Enable the camera to try again.', true);
    console.error(error);
    return;
  }
  const lowResolution = video.videoWidth < 480 || video.videoHeight < 360;
  if (phase === 'measuring') {
    const at = (metadata?.mediaTime ?? video.currentTime);
    const advisory = reason.startsWith('Forehead') || reason.startsWith('Try more even') ||
      reason.startsWith('Weak video');
    const usable = (!reason || advisory) && captured.rgb?.filter(Boolean).length >= 2;
    const canPublish = blinkCheck.observe(at, usable ? eyeOpenness(points) : null);
    scan.push(at, usable ? captured.rgb : null, usable ? captured.face : null, {canPublish});
    confidenceDisplay.update(scan.confidence, scan.lastEvaluation);
    showBars();
    if (reason) updateHint(reason,true);
    else if (lowResolution) updateHint('Low webcam resolution. Use a higher resolution camera if available.',true);
    else if (!canPublish) updateHint('Blink once while facing the camera, then hold still.');
    else if (scan.provisional) updateHint('Early reading. Keep still in even light while we check it.',true);
    else if (confidenceDisplay.weak) updateHint('Signal is weaker. Face even light, clear your forehead and hold still.',true);
    else if (scan.display === null && scan.progress() >= 91) updateHint('Still looking for a steady signal. Keep still in even light.');
    else updateHint(scan.display === null ? 'Hold still while we measure.' : 'Keep still in even light.');
  } else if (phase === 'ready') {
    updateHint(reason || 'Face centered. Start recording when ready.',Boolean(reason));
  }
}

action.addEventListener('click', () => {
  if (phase === 'off') openCamera();
  else if (phase === 'ready' || phase === 'done') {
    scan = new Scan();
    blinkCheck = new BlinkCheck();
    confidenceDisplay = new ConfidenceDisplay();
    setPhase('measuring');
    showBars();
    updateHint('Blink once while facing the camera, then hold still.');
  } else if (phase === 'measuring') {
    setPhase('done');
    if (scan.display === null && !blinkCheck.seen) updateHint('Start another scan and blink once while facing the camera.');
    else if (scan.display === null || scan.provisional) updateHint('Try another scan in steady, even light.');
    else updateHint('Scan complete.');
  }
});
closeCamera.addEventListener('click', () => stopCamera());
document.addEventListener('visibilitychange', () => {
  if (document.hidden && phase === 'measuring') {
    scan.interrupt();
    blinkCheck = new BlinkCheck();
  }
});
window.addEventListener('pagehide', () => stopCamera());
