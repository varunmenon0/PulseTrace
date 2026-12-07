"""Record local lossless estimator-input video and coarse manual pulse marks."""
import argparse
import hashlib
import json
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

from pulsetrace.capture import CameraSession
from pulsetrace.video import Frame

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'examples/extraction-experiments/manual-camera-validation-protocol.json'
BUTTON=(40,605,860,665)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as file:
        while data:=file.read(4*1024*1024):h.update(data)
    return h.hexdigest()


def write_json(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


class ClockedVideo:
    """Decode exact saved frames using logged acquisition times, not playback FPS."""
    def __init__(self,path,frames):
        self.frames=frames;self.timestamp_fallbacks=0
        self.capture=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG)
        if not self.capture.isOpened():
            self.capture.release();raise ValueError('Cannot decode the FFV1 validation video')

    def __enter__(self):return self
    def __exit__(self,*args):self.capture.release()

    def __iter__(self):
        previous=-float('inf')
        for index,item in enumerate(self.frames):
            timestamp=item.get('time_s')
            if (item.get('type')!='frame' or type(item.get('frame_index')) is not int or item.get('frame_index')!=index or isinstance(timestamp,bool)
                    or not isinstance(timestamp,(int,float)) or not np.isfinite(timestamp) or timestamp<=previous):
                raise ValueError('Invalid frame ordering or source timestamps')
            ok,bgr=self.capture.read()
            if not ok:raise ValueError('Video has fewer frames than its timestamp log')
            if list(bgr.shape)!=item.get('shape') or hashlib.sha256(bgr.tobytes()).hexdigest()!=item.get('bgr_sha256'):
                raise ValueError('Decoded frame differs from the recorded estimator input')
            yield Frame(index,float(timestamp),bgr)
            previous=timestamp
        if self.capture.read()[0]:raise ValueError('Video has extra frames absent from its timestamp log')


def verify_video(path,frames):
    count=duplicates=0;previous=None
    with ClockedVideo(path,frames) as reader:
        for frame in reader:
            current=frames[frame.index]['bgr_sha256']
            duplicates+=current==previous;previous=current;count+=1
    return dict(passed=True,decoded_frames=count,identical_adjacent_frames=duplicates,
        scope='Byte identity after lossless encoding; identical images do not establish sensor exposure cadence')


class Recorder:
    """CameraSession sampler: save frames without computing or showing a pulse."""
    def __init__(self,folder,seconds=60.,*,container_fps=30.,writer_factory=None):
        if not np.isfinite(seconds) or not 20<=seconds<=300:raise ValueError('Duration must be 20-300 seconds')
        if not np.isfinite(container_fps) or container_fps<=0:raise ValueError('Invalid playback FPS')
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=False)
        self.seconds=float(seconds);self.container_fps=float(container_fps);self.writer_factory=writer_factory
        self.lock=threading.RLock();self.started=None;self.until=None;self.closed=False;self.writer=None;self.shape=None
        self.frames=[];self.marks=[]
        self.frame_log=(self.folder/'frames.jsonl').open('x');self.mark_log=(self.folder/'marks.jsonl').open('x')
        self.meta=dict(version=1,status='preparing',protocol_sha256=digest(PROTOCOL),requested_seconds=self.seconds,
            source_clock='Host monotonic frame-read completion time since acquisition start; sensor timestamps unverified',
            reference_clock='Same host clock at mouse callback processing; human/input latency unmeasured',
            reference_kind='manual_mouse_marks',sensor_quality_reference=False,
            video='vid.avi',playback_fps=self.container_fps,analysis_clock='frames.jsonl, never container FPS',
            requested_capture_size=[640,480],camera_controls='off; automatic device settings',
            frames_saved=True,audio_saved=False,uploads=False,estimates_shown_during_capture=False,
            recorder_script_sha256=digest(Path(__file__)),capture_ui='Frozen preview and static text; no countdown or pulse-synchronous feedback',
            pixel_scope='Processed camera BGR frames at the existing size bound; not sensor RAW')
        write_json(self.folder/'session.json',self.meta)

    def start(self,now):
        with self.lock:
            if self.closed or self.started is not None:raise ValueError('Recording already started or closed')
            if isinstance(now,bool) or not np.isfinite(now) or now<0:raise ValueError('Invalid recording start')
            self.started=float(now);self.until=self.started+self.seconds

    def mark(self,now):
        with self.lock:
            if isinstance(now,bool) or not np.isfinite(now):raise ValueError('Invalid pulse mark time')
            if self.closed or self.started is None or not self.started<=now<=self.until:return False
            if not np.isfinite(now) or (self.marks and now<=self.marks[-1]['time_s']):raise ValueError('Pulse mark times must increase')
            item=dict(type='manual_beat',mark_index=len(self.marks),time_s=float(now))
            self.marks.append(item);self.mark_log.write(json.dumps(item)+'\n');self.mark_log.flush()
            return True

    def sample(self,bgr,points,timestamp):
        if isinstance(timestamp,bool) or not np.isfinite(timestamp):raise ValueError('Invalid frame time')
        empty=SimpleNamespace(time=float(timestamp),background=None,reset_reason=None)
        with self.lock:
            if self.closed or self.started is None or not self.started<=timestamp<=self.until:return empty
            if (bgr.dtype!=np.uint8 or bgr.ndim!=3 or bgr.shape[2]!=3 or any(n%2 for n in bgr.shape[:2])):
                raise ValueError('Lossless validation requires even-sized uint8 BGR frames')
            if not np.isfinite(timestamp) or (self.frames and timestamp<=self.frames[-1]['time_s']):
                raise ValueError('Recorded frame timestamps must increase')
            if self.shape is not None and bgr.shape!=self.shape:raise ValueError('Camera format changed during recording')
            if self.writer is None:
                self.shape=bgr.shape;size=(bgr.shape[1],bgr.shape[0])
                self.writer=(self.writer_factory(self.folder/'vid.avi',self.container_fps,size) if self.writer_factory else
                    cv2.VideoWriter(str(self.folder/'vid.avi'),cv2.CAP_FFMPEG,cv2.VideoWriter_fourcc(*'FFV1'),self.container_fps,size))
                if not self.writer.isOpened():raise OSError('FFV1 encoder unavailable; no lossy fallback is used')
            self.writer.write(bgr)
            item=dict(type='frame',frame_index=len(self.frames),time_s=float(timestamp),shape=list(bgr.shape),
                bgr_sha256=hashlib.sha256(bgr.tobytes()).hexdigest())
            self.frames.append(item);self.frame_log.write(json.dumps(item)+'\n');self.frame_log.flush()
        return empty

    def close(self):
        with self.lock:
            if self.closed:return
            if self.writer is not None:self.writer.release()
            self.frame_log.close();self.mark_log.close();self.closed=True

    def finish(self,*,stopped_at=None,capture=None,error=None):
        self.close();status='failed' if error else 'cancelled' if self.started is None else 'interrupted'
        if not error and self.until is not None and stopped_at is not None and stopped_at>=self.until:status='complete'
        check=None
        if not error and self.frames:
            try:check=verify_video(self.folder/'vid.avi',self.frames)
            except Exception as exc:error=str(exc);status='failed'
        if self.started is not None and not self.frames:error=error or 'No video frames recorded';status='failed'
        span=self.frames[-1]['time_s']-self.frames[0]['time_s'] if len(self.frames)>1 else 0
        self.meta.update(status=status,error=error,started_at_s=self.started,planned_end_s=self.until,stopped_at_s=stopped_at,
            frame_count=len(self.frames),manual_mark_count=len(self.marks),capture_timing=capture,
            observed_saved_frame_fps=(len(self.frames)-1)/span if span>0 else None,frame_verification=check,
            sha256={name:digest(self.folder/name) for name in ('vid.avi','frames.jsonl','marks.jsonl') if (self.folder/name).is_file()})
        write_json(self.folder/'session.json',self.meta)
        return self.meta


def load_session(folder):
    folder=Path(folder);meta=json.loads((folder/'session.json').read_text())
    if meta.get('version')!=1 or meta.get('status') not in ('complete','interrupted'):
        raise ValueError('Validation recording is incomplete or failed')
    if meta.get('protocol_sha256')!=digest(PROTOCOL):raise ValueError('Unknown validation capture protocol')
    if not (meta.get('frame_verification') or {}).get('passed'):raise ValueError('Saved frames were not verified')
    for name in ('vid.avi','frames.jsonl','marks.jsonl'):
        if digest(folder/name)!=meta.get('sha256',{}).get(name):raise ValueError('Recording files differ from session hashes')
    frames=[json.loads(line) for line in (folder/'frames.jsonl').read_text().splitlines()]
    marks=[json.loads(line) for line in (folder/'marks.jsonl').read_text().splitlines()]
    if not frames or len(frames)!=meta.get('frame_count') or len(marks)!=meta.get('manual_mark_count'):
        raise ValueError('Recording counts differ from session metadata')
    start,end=meta.get('started_at_s'),meta.get('planned_end_s')
    if (not isinstance(start,(int,float)) or not isinstance(end,(int,float)) or not np.isfinite([start,end]).all() or end<=start):
        raise ValueError('Invalid recording interval')
    if any(not isinstance(f.get('time_s'),(int,float)) or not start<=f['time_s']<=end for f in frames):
        raise ValueError('Frame timestamps fall outside the recording interval')
    for index,item in enumerate(marks):
        t=item.get('time_s')
        if (item.get('type')!='manual_beat' or item.get('mark_index')!=index or isinstance(t,bool)
                or not isinstance(t,(int,float)) or not np.isfinite(t) or not start<=t<=end
                or (index and t<=marks[index-1]['time_s'])):raise ValueError('Invalid manual mark ordering or times')
    return meta,frames,np.array([m['time_s'] for m in marks],float)


class MouseEdges:
    """Count physical press edges, including a double-click without duplicating it."""
    def __init__(self,pressed):self.pressed=False;self.callback=pressed
    def __call__(self,event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONUP:self.pressed=False
        elif event in (cv2.EVENT_LBUTTONDOWN,cv2.EVENT_LBUTTONDBLCLK):
            if not self.pressed and BUTTON[0]<=x<=BUTTON[2] and BUTTON[1]<=y<=BUTTON[3]:self.callback()
            self.pressed=True


def preview(bgr,recorder,now,ready):
    from PIL import Image,ImageDraw
    from pulsetrace.demo_layout import text
    image=Image.new('RGB',(900,710),'#FBFBFD');draw=ImageDraw.Draw(image)
    text(draw,'PulseTrace · Validation',(40,25),26,bold=True)
    text(draw,'Local video and manual pulse marks',(40,65),16,'#6E6E73')
    if bgr is not None:
        h,w=bgr.shape[:2];scale=min(620/w,470/h)
        photo=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).resize((round(w*scale),round(h*scale)))
        image.paste(photo,(40,110))
    active=recorder.started is not None
    text(draw,'Recording' if active else 'Duration',(700,140),17,'#6E6E73')
    text(draw,f'{recorder.seconds:g}s',(695,180),52)
    text(draw,'Marks saved',(700,305),17,'#6E6E73');text(draw,'silently',(700,340),25)
    if active:text(draw,'View held still',(700,420),16,'#6E6E73')
    label='Click once per pulse you feel' if active else f'Start {recorder.seconds:g}-second recording' if ready else 'Preparing camera…'
    draw.rounded_rectangle(BUTTON,radius=10,fill='#E8E8ED' if not ready else '#E0EAF5')
    text(draw,label,(60,623),21,'#1D1D1F' if ready else '#6E6E73')
    text(draw,'Keep your head and lighting still. Q or Esc stops.',(40,682),14,'#6E6E73')
    return cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)


def record(output,*,seconds=60.,device=0):
    if type(device) is not int or device<0:raise ValueError('Camera index must be nonnegative')
    rec=Recorder(output,seconds);camera=None;stopped=None;error=None
    class NoTracking:
        def detect(self,*args):return None
    window='PulseTrace validation';ready=False
    print('This diagnostic saves local face video and manual pulse marks. No audio or uploads.',flush=True)
    try:
        with CameraSession(NoTracking(),rec,device=device,capture_size=(640,480),controls_policy='off') as camera:
            def click():
                now=time.monotonic()-camera.started
                if ready:
                    if rec.started is None:
                        rec.start(now)
                        print(f'Recording for {seconds:g} seconds. The preview stays still; click once per felt pulse.',flush=True)
                    else:rec.mark(now)
            cv2.namedWindow(window,cv2.WINDOW_AUTOSIZE);cv2.setMouseCallback(window,MouseEdges(click))
            frozen_view=None
            while True:
                while True:
                    try:camera.queue.get_nowait()
                    except queue.Empty:break
                stopped=time.monotonic()-camera.started
                if rec.until is not None and stopped>=rec.until:break
                if camera.done.is_set():
                    if camera.error:raise OSError(camera.error)
                    raise OSError('Camera stopped before the recording finished')
                frame=camera.latest_preview();ready=frame is not None and stopped>=3
                if frozen_view is None:
                    view=preview(None if frame is None else frame[0],rec,stopped,ready)
                    if rec.started is not None:frozen_view=view.copy()
                else:view=frozen_view
                cv2.imshow(window,view)
                if cv2.waitKey(10)&0xFF in (27,ord('q'),ord('Q')):break
                try:
                    if cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:break
                except cv2.error:break  # Closing the window is a normal early stop.
    except KeyboardInterrupt:pass
    except Exception as exc:error=str(exc)
    finally:
        try:cv2.destroyAllWindows()
        finally:
            print('Checking saved video frame identity…',flush=True)
            if camera is not None:error=error or camera.error
            result=rec.finish(stopped_at=stopped,capture=None if camera is None else camera.statistics(),error=error)
    print(json.dumps(dict(status=result['status'],frames=result['frame_count'],pulse_marks=result['manual_mark_count'],
        frame_identity_verified=result['frame_verification'] is not None and result['frame_verification']['passed'],
        output=str(Path(output).resolve()),error=result['error']),indent=2),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--seconds',type=float,default=60.)
    parser.add_argument('--camera',type=int,default=0)
    args=parser.parse_args()
    try:result=record(args.output,seconds=args.seconds,device=args.camera)
    except (ValueError,OSError) as exc:parser.exit(2,str(exc)+'\n')
    raise SystemExit(1 if result['status']=='failed' else 0)
