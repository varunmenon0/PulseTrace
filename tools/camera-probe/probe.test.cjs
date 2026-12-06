// Optional Node test of camera lifecycle/reporting; opens no real camera.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const elements=Object.fromEntries(['start','stop','copy','video','status','report'].map(id=>[id,{addEventListener(type,fn){this[type]=fn;}}]));
let callback,stops=0,calls=[],copied,resolvePending;
elements.video.play=async()=>{};
elements.video.requestVideoFrameCallback=fn=>{callback=fn;};
const track={stop(){stops++;},getCapabilities(){return {width:{min:320,max:1920},exposureMode:['continuous','manual'],zoom:{min:1,max:2},deviceId:'excluded'};},getSettings(){return {width:640,height:480,frameRate:30,deviceId:'excluded'};}};
const stream={getTracks:()=>[track],getVideoTracks:()=>[track]};
const context={document:{getElementById:id=>elements[id]},window:{addEventListener(type,fn){this[type]=fn;}},navigator:{userAgent:'fixture',mediaDevices:{async getUserMedia(constraints){calls.push(constraints);return stream;}},clipboard:{async writeText(text){copied=text;}}}};
vm.runInNewContext(fs.readFileSync(__dirname+'/probe.js','utf8'),context);
(async()=>{
  await elements.start.click();
  assert.equal(calls.length,1);assert.equal(calls[0].audio,false);assert.equal(calls[0].video.frameRate.ideal,30);
  callback(0,{presentedFrames:1});callback(1000,{presentedFrames:31});
  let result=JSON.parse(elements.report.textContent);
  assert.equal(result.deliveredVideoFps,30);assert.equal(result.settings.width,640);
  assert.equal(result.manualModeAdvertised.exposureMode,true);assert.equal(result.manualModeAdvertised.focusMode,null);
  assert.equal(JSON.stringify(result).includes('excluded'),false);
  await elements.copy.click();assert.equal(JSON.parse(copied).status,'running');
  elements.stop.click();assert.equal(stops,1);assert.equal(elements.video.srcObject,null);
  const oldCallback=callback;oldCallback(2000,{presentedFrames:61});assert.equal(JSON.parse(elements.report.textContent).status,'stopped');
  context.navigator.mediaDevices.getUserMedia=()=>new Promise(resolve=>{resolvePending=resolve;});
  const pending=elements.start.click();elements.stop.click();resolvePending(stream);await pending;
  assert.equal(stops,2);assert.equal(elements.video.srcObject,null);
  console.log('Camera probe lifecycle, FPS reporting, capability fields and cancellation checks passed.');
})().catch(error=>{console.error(error);process.exitCode=1;});
