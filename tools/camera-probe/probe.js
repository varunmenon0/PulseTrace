'use strict';
const elements=Object.fromEntries(['start','stop','copy','video','status','report'].map(id=>[id,document.getElementById(id)]));
const properties=['width','height','frameRate','exposureMode','exposureTime','exposureCompensation','whiteBalanceMode','colorTemperature','focusMode','focusDistance','zoom','brightness','contrast','saturation','sharpness','backgroundBlur','lightingCorrection','faceFraming','eyeGazeCorrection'];
const requested={video:{facingMode:'user',width:{ideal:1280},height:{ideal:720},frameRate:{ideal:30}},audio:false};
let stream=null,report=null,generation=0;
function selected(values){return Object.fromEntries(properties.filter(key=>values[key]!==undefined).map(key=>[key,values[key]]));}
function show(){elements.report.textContent=JSON.stringify(report,null,2);elements.copy.disabled=false;}
function release(){if(stream)stream.getTracks().forEach(track=>track.stop());stream=null;elements.video.srcObject=null;elements.stop.disabled=true;}
function stop(){generation++;release();elements.start.disabled=false;elements.status.textContent='Camera stopped. The last report is still available to copy.';if(report){report.status='stopped';show();}}
async function start(){
  const ticket=++generation;release();elements.start.disabled=true;elements.stop.disabled=false;
  elements.status.textContent='Waiting for camera permission…';
  let acquired=null;
  try{
    acquired=await navigator.mediaDevices.getUserMedia(requested);
    if(ticket!==generation){acquired.getTracks().forEach(track=>track.stop());return;}
    stream=acquired;const track=stream.getVideoTracks()[0];
    const available=typeof track.getCapabilities==='function';
    const capabilities=available?track.getCapabilities():{};
    report={status:'running',browser:navigator.userAgent,requested,
      settings:selected(track.getSettings()),capabilitiesAvailable:available,capabilities:selected(capabilities),
      manualModeAdvertised:Object.fromEntries(['exposureMode','whiteBalanceMode','focusMode'].map(key=>[key,capabilities[key]===undefined?null:Array.isArray(capabilities[key])&&capabilities[key].includes('manual')])),
      deliveredVideoFps:null,observedSeconds:0,
      note:'Read-only capability report, not a lock test. FPS measures delivered video, not sensor exposure timestamps. No video or physiological values are transmitted.'};
    elements.video.srcObject=stream;await elements.video.play();
    if(ticket!==generation)return;
    elements.status.textContent='Camera running. Wait at least 10 seconds before copying the report.';
    show();let firstTime=null,firstFrames=null,callbacks=0,lastVideoTime=-1,lastReportTime=0;
    function observe(now,metadata){
      if(ticket!==generation||stream!==acquired)return;
      callbacks++;
      const frames=metadata&&Number.isFinite(metadata.presentedFrames)?metadata.presentedFrames:callbacks;
      if(firstTime===null){firstTime=now;firstFrames=frames;}
      const elapsed=now-firstTime;
      if(elapsed>0&&now-lastReportTime>=1000){
        report.observedSeconds=Math.round(elapsed/100)/10;
        report.deliveredVideoFps=Math.round((frames-firstFrames)*10000/elapsed)/10;
        report.settings=selected(track.getSettings());lastReportTime=now;show();
      }
    }
    if(typeof elements.video.requestVideoFrameCallback==='function'){
      const frame=(now,metadata)=>{if(ticket!==generation)return;observe(now,metadata);elements.video.requestVideoFrameCallback(frame);};
      elements.video.requestVideoFrameCallback(frame);
    }else{
      const frame=now=>{if(ticket!==generation)return;if(elements.video.currentTime!==lastVideoTime){lastVideoTime=elements.video.currentTime;observe(now,null);}requestAnimationFrame(frame);};
      requestAnimationFrame(frame);
    }
  }catch(error){
    if(ticket!==generation)return;
    release();elements.start.disabled=false;
    elements.status.textContent='Camera check failed: '+error.message;
    report={status:'error',error:error.name,message:error.message};show();
  }
}
elements.start.addEventListener('click',start);
elements.stop.addEventListener('click',stop);
elements.copy.addEventListener('click',async()=>{
  try{await navigator.clipboard.writeText(JSON.stringify(report,null,2));elements.status.textContent='Report copied. Stop the camera when finished.';}
  catch{elements.status.textContent='Select and copy the report below.';}
});
window.addEventListener('pagehide',stop);
