"""Independent camera acquisition and sampling with bounded, latest-frame handoff."""
import queue
from copy import deepcopy
import threading
import time

import cv2
import numpy as np


def validate_capture_size(size):
    if size is None:return None
    try:values=tuple(size)
    except TypeError as exc:raise ValueError('Capture size must be WIDTH HEIGHT positive integers') from exc
    if len(values)!=2 or any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) or v<1 for v in values):
        raise ValueError('Capture size must be WIDTH HEIGHT positive integers')
    return tuple(int(v) for v in values)


def processing_frame(frame,size):
    """Fit within the requested bounds, preserving aspect ratio; never upscale."""
    if size is None:return frame
    h,w=frame.shape[:2];scale=min(1.,size[0]/w,size[1]/h)
    if scale==1:return frame
    return cv2.resize(frame,(max(1,int(w*scale)),max(1,int(h*scale))),interpolation=cv2.INTER_AREA)


class CameraSession:
    def __init__(self, tracker, sampler, *, device=0, queue_size=120,
                 capture_factory=None, clock=time.monotonic,capture_size=None,
                 controls_policy='off', controls_factory=None, video_feedback=False):
        if not isinstance(queue_size, int) or isinstance(queue_size, bool) or queue_size < 1:
            raise ValueError('Camera queue_size must be a positive integer')
        if not isinstance(device, int) or device < 0:
            raise ValueError('Camera index must be a nonnegative integer')
        self.tracker, self.sampler, self.device = tracker, sampler, device
        self.video_feedback = video_feedback
        if controls_policy not in ('off','auto-lock'):raise ValueError('Unknown camera controls policy')
        self.controls_policy=controls_policy
        self.controls_factory=controls_factory
        self.controls_request=threading.Event()
        self.controls_report=dict(policy=controls_policy,status='off' if controls_policy=='off' else 'initializing',
                                  controls={},adjusting=False)
        self.capture_size=validate_capture_size(capture_size)
        self.resolution_accepted=None
        self.processing_shape=None
        self.resized_frames=0
        self.capture_factory = capture_factory or cv2.VideoCapture
        self.clock = clock
        self.queue = queue.Queue(maxsize=queue_size)
        self.frame_queue = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.done = threading.Event()
        self.capture_done = threading.Event()
        self.lock = threading.Lock()
        self.preview = None
        self.error = None
        self.frames = self.dropped_samples = 0
        self.captured_frames = self.replaced_frames = 0
        self.reported_fps = self.backend = self.frame_shape = None
        self.first_capture_time = self.last_capture_time = None
        self.read_interval_total = self.read_interval_max = 0.
        self.queue_wait_total = self.queue_wait_max = 0.
        self.sampling_total = self.sampling_max = 0.
        self.age_total = self.age_max = 0.

    def __enter__(self):
        self.started = self.clock()
        self.thread = threading.Thread(target=self._sample, name='pulsetrace-sampling', daemon=True)
        self.capture_thread = threading.Thread(target=self._capture, name='pulsetrace-acquisition', daemon=True)
        self.thread.start()
        self.capture_thread.start()
        return self

    def _fail(self, exc):
        with self.lock:
            if self.error is None:
                self.error = str(exc)

    def _capture(self):
        camera = None
        controller = None
        last_controls_poll=-float('inf')
        try:
            camera = self.capture_factory(self.device)
            if not camera.isOpened():
                raise OSError('Cannot open camera; check its index and camera permission')
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Best effort; backend may ignore it.
            if self.capture_size is not None:
                accepted={}
                for name,prop,value in (('width',cv2.CAP_PROP_FRAME_WIDTH,self.capture_size[0]),
                                        ('height',cv2.CAP_PROP_FRAME_HEIGHT,self.capture_size[1])):
                    try:accepted[name]=bool(camera.set(prop,value))
                    except Exception:accepted[name]=False
                with self.lock:self.resolution_accepted=accepted
            try:
                fps = float(camera.get(cv2.CAP_PROP_FPS))
                with self.lock:
                    self.reported_fps = fps if np.isfinite(fps) and fps > 0 else None
            except Exception:
                pass  # Metadata must not prevent capture.
            try:
                backend = camera.getBackendName()
                with self.lock:
                    self.backend = str(backend)
            except Exception:
                pass
            if self.controls_policy!='off':
                from .camera_controls import make_camera_controls
                factory=self.controls_factory or make_camera_controls
                controller=factory(self.backend,self.device,policy=self.controls_policy)
            while not self.stop.is_set():
                ok, frame = camera.read()
                completed = time.perf_counter()
                timestamp = self.clock()-self.started
                if not ok:
                    if not self.stop.is_set():
                        raise OSError('Camera stopped delivering frames')
                    break
                if controller is not None:
                    if self.controls_request.is_set():
                        controller.request_lock(timestamp)
                        self.controls_request.clear()
                    if timestamp-last_controls_poll>=.25:
                        report=controller.observe(timestamp)
                        report['observed_at_s']=timestamp
                        with self.lock:self.controls_report=report
                        last_controls_poll=timestamp
                with self.lock:
                    if self.last_capture_time is not None:
                        interval = timestamp-self.last_capture_time
                        self.read_interval_total += interval
                        self.read_interval_max = max(self.read_interval_max, interval)
                    else:
                        self.first_capture_time = timestamp
                    self.last_capture_time = timestamp
                    self.frame_shape = list(frame.shape)
                    self.captured_frames += 1
                packet = (frame, timestamp, completed)
                try:
                    self.frame_queue.put_nowait(packet)
                except queue.Full:
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                    else:
                        with self.lock:
                            self.replaced_frames += 1
                    self.frame_queue.put_nowait(packet)
        except Exception as exc:
            self._fail(exc)
        finally:
            try:
                if controller is not None:
                    try:
                        controller.restore()
                        with self.lock:self.controls_report['restoration']='completed'
                    except Exception as exc:
                        with self.lock:self.controls_report['restoration']='failed: '+str(exc)
                if camera is not None:
                    camera.release()
            except Exception as exc:
                self._fail(exc)
            finally:
                self.capture_done.set()

    def _sample(self):
        previous_raw_shape=None
        latest_observation = None
        observed_at = -float('inf')
        if self.video_feedback:
            from .capture_guidance import CONFIG, observe_frame
        try:
            while not self.stop.is_set():
                try:
                    frame, timestamp, completed = self.frame_queue.get(timeout=.05)
                except queue.Empty:
                    if self.capture_done.is_set():
                        break
                    continue
                began = time.perf_counter()
                raw_shape=frame.shape
                frame=processing_frame(frame,self.capture_size)
                points = self.tracker.detect(frame, timestamp)
                sample = self.sampler.sample(frame, points, timestamp)
                if previous_raw_shape is not None and raw_shape!=previous_raw_shape:
                    sample.reset_reason='camera_format_change'
                if self.video_feedback:
                    if raw_shape != previous_raw_shape or timestamp-observed_at >= CONFIG['observation_interval_seconds']:
                        latest_observation = observe_frame(frame, raw_shape)
                        observed_at = timestamp
                    sample.video_observation = latest_observation
                previous_raw_shape=raw_shape
                finished = time.perf_counter()
                with self.lock:
                    self.processing_shape=list(frame.shape)
                    self.resized_frames+=raw_shape!=frame.shape
                    self.preview = (frame, points, timestamp, sample.background)
                    self.frames += 1
                    wait, work, age = began-completed, finished-began, finished-completed
                    self.queue_wait_total += wait
                    self.queue_wait_max = max(self.queue_wait_max, wait)
                    self.sampling_total += work
                    self.sampling_max = max(self.sampling_max, work)
                    self.age_total += age
                    self.age_max = max(self.age_max, age)
                try:
                    self.queue.put_nowait(sample)
                except queue.Full:
                    try:
                        self.queue.get_nowait()
                    except queue.Empty:
                        pass
                    else:
                        with self.lock:
                            self.dropped_samples += 1
                    self.queue.put_nowait(sample)
        except Exception as exc:
            self._fail(exc)
        finally:
            self.stop.set()
            self.done.set()

    def statistics(self):
        """Observed host timings; neither sensor exposure times nor a throughput guarantee."""
        with self.lock:
            span = None if self.first_capture_time is None else self.last_capture_time-self.first_capture_time
            def mean(total, count): return total/count if count > 0 else None
            result=dict(acquired_frames=self.captured_frames, sampled_frames=self.frames,
                replaced_unsampled_frames=self.replaced_frames, dropped_sample_queue_entries=self.dropped_samples,
                pending_unsampled_frames=self.frame_queue.qsize(), reported_camera_fps=self.reported_fps,
                observed_read_fps=(self.captured_frames-1)/span if span is not None and span > 0 else None,
                backend=self.backend, latest_frame_shape=self.frame_shape,
                requested_capture_size=None if self.capture_size is None else list(self.capture_size),
                resolution_request_accepted=self.resolution_accepted,
                latest_processing_frame_shape=self.processing_shape,software_resized_frames=self.resized_frames,
                mean_read_interval_s=mean(self.read_interval_total,self.captured_frames-1),
                max_read_interval_s=self.read_interval_max,
                mean_sampling_queue_wait_s=mean(self.queue_wait_total,self.frames),
                max_sampling_queue_wait_s=self.queue_wait_max,
                mean_tracking_and_sampling_s=mean(self.sampling_total,self.frames),
                max_tracking_and_sampling_s=self.sampling_max,
                mean_read_to_sample_s=mean(self.age_total,self.frames), max_read_to_sample_s=self.age_max,
                timestamp_basis='Host monotonic read-completion times; sensor exposure timing unverified')
            if self.controls_policy!='off':result['camera_controls']=deepcopy(self.controls_report)
            return result

    def request_controls_lock(self):
        self.controls_request.set()

    def latest_preview(self, *, include_background=False):
        with self.lock:
            return self.preview if include_background or self.preview is None else self.preview[:3]

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=3)
        self.capture_thread.join(timeout=3)
        if self.thread.is_alive() or self.capture_thread.is_alive():
            raise OSError('Camera capture did not stop; close the camera session before restarting')
