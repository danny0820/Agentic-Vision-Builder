"""Bounded camera/video sessions using the same freely assembled executor."""
import copy
import json
import math
import multiprocessing
import os
from pathlib import Path
import queue
import threading
import time
from typing import Literal

import cv2
import psutil
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from . import lifecycle, pipelines
from .pipeline_runtime import detection_roi_bounds, pixel_params

router = APIRouter()
api = None
ACTIVE = {'starting', 'running', 'stopping'}
_runtimes = {}
_frames = {}
# Latest (frame_id, jpeg) per session for the live MJPEG stream; replaced atomically.
_latest = {}
_frame_ready = threading.Condition()
MAX_HISTORY = 30
MAX_EVENT_HISTORY_BYTES = 256 * 1024
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}


def bounded_events(previous, incoming, omitted=0):
    """Retain recent events within both count and byte budgets, never metrics."""
    entries = []
    total = 2  # JSON array brackets.
    for event in previous + incoming:
        size = len(json.dumps(event, ensure_ascii=False, allow_nan=False).encode('utf-8')) + 2
        if size + 2 > MAX_EVENT_HISTORY_BYTES:
            omitted += 1
            continue
        entries.append((event, size))
        total += size
        while len(entries) > 256 or total > MAX_EVENT_HISTORY_BYTES:
            _, removed_size = entries.pop(0)
            total -= removed_size
            omitted += 1
    return [entry[0] for entry in entries], omitted


def _capture_worker(source, is_camera, channel, stop, captured, dropped, camera_driver='usb'):
    """Own capture in a child: a stalled driver cannot retain the camera on Stop."""
    capture = None

    def send(item, latest=False):
        while not stop.is_set():
            try:
                channel.put(item, timeout=.05)
                return True
            except queue.Full:
                if latest:
                    try:
                        previous = channel.get(timeout=.05)
                        if previous[0] == 'frame':
                            with dropped.get_lock():
                                dropped.value += 1
                    except queue.Empty:
                        pass
        return False

    try:
        is_flir = is_camera and camera_driver == 'flir'
        if is_flir:
            flir_python = os.getenv('INSPECTFLOW_FLIR_PYTHON', '').strip()
            if flir_python:
                from .flir_bridge import BridgeCamera
                capture = BridgeCamera(source, flir_python)
            else:
                from .flir_camera import BlackflyCamera
                capture = BlackflyCamera(source)
            capture.open()
        else:
            capture = cv2.VideoCapture(source)
            if not capture.isOpened():
                raise ValueError('無法開啟相機或影片，請確認裝置、權限與檔案格式')
            if is_camera:
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        frame_id = 0
        last_frame = time.monotonic()
        while not stop.is_set():
            success, frame = capture.read()
            if not success or frame is None:
                if is_camera:
                    if is_flir and time.monotonic() - last_frame < (5. if frame_id == 0 else 4.):
                        stop.wait(.01)
                        continue
                    raise ValueError('相機讀取失敗或裝置已中斷')
                if frame_id == 0:
                    raise ValueError('影片沒有可解碼的影格')
                send(('end',), latest=False)
                return
            if frame.shape[0] * frame.shape[1] > 16_000_000:
                raise ValueError('影格超過 1600 萬像素限制')
            frame_id += 1
            last_frame = time.monotonic()
            with captured.get_lock():
                captured.value = frame_id
            if is_camera:
                timestamp = time.monotonic()
            else:
                timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.
                fps = capture.get(cv2.CAP_PROP_FPS)
                fallback = (frame_id-1) / fps if math.isfinite(fps) and fps > 0 else frame_id-1
                if not math.isfinite(timestamp) or timestamp < 0 or (frame_id > 1 and timestamp <= previous_timestamp):
                    timestamp = fallback
                previous_timestamp = timestamp
            if not send(('frame', frame_id, timestamp, frame), latest=is_camera):
                return
    except Exception as exc:
        send(('error', str(exc)), latest=is_camera)
    finally:
        if capture is not None:
            capture.release()


class CaptureReader:
    def __init__(self, source, is_camera, camera_driver='usb'):
        self.camera_driver = camera_driver
        context = multiprocessing.get_context('spawn')
        self.channel = context.Queue(maxsize=1)
        self.stop = context.Event()
        self.captured = context.Value('q', 0)
        self.dropped = context.Value('q', 0)
        self.process = context.Process(target=_capture_worker,
                                       args=(source, is_camera, self.channel, self.stop, self.captured, self.dropped,
                                             camera_driver),
                                       daemon=True, name='inspectflow-camera')
        self.process.start()
        self.ended = False
        self.closed = False
        self._close_lock = threading.Lock()

    @property
    def dropped_frames(self):
        return self.dropped.value

    @property
    def captured_frames(self):
        return self.captured.value

    def read(self, timeout=.25):
        if self.ended or self.closed:
            return None
        try:
            item = self.channel.get(timeout=timeout)
        except queue.Empty as exc:
            if not self.process.is_alive():
                raise ValueError('取像程序意外停止') from exc
            raise TimeoutError('等待影格') from exc
        if item[0] == 'error':
            raise ValueError(item[1])
        if item[0] == 'end':
            self.ended = True
            return None
        return item[1], item[2], item[3]

    def close(self):
        with self._close_lock:
            if self.closed:
                return
            self.closed = True
            descendants = []
            if self.camera_driver == 'flir' and self.process.is_alive():
                try:
                    descendants = psutil.Process(self.process.pid).children(
                        recursive=True)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            self.stop.set()
            self.process.join(timeout=2. if self.camera_driver == 'flir' else 1.)
            if self.process.is_alive():
                if self.camera_driver == 'flir':
                    try:
                        for child in psutil.Process(self.process.pid).children(
                                recursive=True):
                            if child not in descendants:
                                descendants.append(child)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                self.process.terminate()
                self.process.join(timeout=1.)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=1.)
            for child in reversed(descendants):
                try:
                    child.terminate()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            _, alive = psutil.wait_procs(descendants, timeout=.5)
            for child in alive:
                try:
                    child.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            psutil.wait_procs(alive, timeout=.5)
            self.channel.cancel_join_thread()
            self.channel.close()


def register(app, module):
    global api
    api = module
    with api.db() as connection:
        connection.execute('CREATE TABLE IF NOT EXISTS realtime_sessions(id TEXT PRIMARY KEY, project_id TEXT NOT NULL, body TEXT NOT NULL)')
        connection.execute('CREATE TABLE IF NOT EXISTS realtime_videos(id TEXT PRIMARY KEY, project_id TEXT NOT NULL, body TEXT NOT NULL)')
        for row in connection.execute('SELECT id,body FROM realtime_sessions').fetchall():
            session = json.loads(row['body'])
            if session['status'] in ACTIVE:
                session.update(status='failed', interrupted=True, error='服務已重新啟動；請建立新執行階段，產品追蹤與計數不會延續', finished_at=time.time())
                connection.execute('UPDATE realtime_sessions SET body=? WHERE id=?', (json.dumps(session, ensure_ascii=False), row['id']))
    app.include_router(router)
    app.router.add_event_handler('shutdown', shutdown)


def shutdown():
    for runtime in list(_runtimes.values()):
        runtime['stop'].set()
        if runtime.get('capture') is not None:
            runtime['capture'].close()
    for runtime in list(_runtimes.values()):
        runtime['thread'].join(timeout=5.)


def require_idle():
    if api is None:
        return
    with api.db() as connection:
        rows = connection.execute('SELECT body FROM realtime_sessions').fetchall()
    if any(json.loads(row['body'])['status'] in ACTIVE for row in rows):
        raise HTTPException(409, '已有 Real-time 檢測執行中，請先停止再進行此操作')


def _save(session):
    encoded = json.dumps(session, ensure_ascii=False, allow_nan=False)
    with api.db() as connection:
        connection.execute('INSERT OR REPLACE INTO realtime_sessions VALUES(?,?,?)', (session['id'], session['project_id'], encoded))


def _get(identifier):
    with api.db() as connection:
        row = connection.execute('SELECT body FROM realtime_sessions WHERE id=?', (identifier,)).fetchone()
    if row is None:
        raise HTTPException(404, '找不到即時檢測執行階段')
    session = json.loads(row['body'])
    api.load_project(session['project_id'])
    return session


def public_session(session):
    result = {key: copy.deepcopy(value) for key, value in session.items() if not key.startswith('_')}
    result['stale'] = bool(session.get('last_result')) and session['status'] != 'running'
    result['elapsed_ms'] = round(1000 * (session.get('finished_at', time.time()) - session.get('started_at', time.time())))
    result['preview_url'] = f'/api/realtime/sessions/{session["id"]}/frame?frame_id={session["frame_id"]}' if session.get('last_result') else None
    return result


def _prune():
    with api.db() as connection:
        rows = connection.execute('SELECT id,body FROM realtime_sessions ORDER BY rowid DESC').fetchall()
        for row in rows[MAX_HISTORY:]:
            saved = json.loads(row['body'])
            if saved['status'] not in ACTIVE:
                if not saved.get('agent_task_id'):
                    connection.execute('DELETE FROM realtime_sessions WHERE id=?', (row['id'],))
                _frames.pop(row['id'], None)
                _latest.pop(row['id'], None)


OVERLAY_PASS = (70, 210, 120)
OVERLAY_REJECT = (60, 60, 230)
# Decision labels or routes that mark an object as failing inspection (drawn red).
REJECT_DECISIONS = {'NG', 'FAIL', 'REJECT', 'DEFECT', 'REVIEW', '不良', '不良品', '異常', '瑕疵'}


def _rejected(obj):
    if obj.get('pass') is False:
        return True
    return any(isinstance(obj.get(key), str) and obj[key].strip().upper() in REJECT_DECISIONS
               for key in ('route', 'decision_label'))


def _overlay(image, payload, flow):
    canvas = image.copy()
    for obj in payload['objects']:
        left, top, right, bottom = [round(value) for value in obj['bbox']]
        color = OVERLAY_REJECT if _rejected(obj) else OVERLAY_PASS
        cv2.rectangle(canvas, (left, top), (right, bottom), color, 2)
        label = obj.get('decision_label') or obj.get('classification', {}).get('label') or obj.get('label', '')
        text = f'#{obj["track_id"]} {label}' if obj.get('track_id') else str(label)
        cv2.putText(canvas, text, (left, max(16, top-5)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
    height, width = image.shape[:2]
    # The region detections were actually kept in: the flow's ROI intersected with the version's.
    effective = next((output['roi_bbox'] for output in payload['outputs'].values()
                      if isinstance(output, dict) and output.get('roi_bbox')), None)
    for node in flow['nodes']:
        data = node['data']
        if data['kind'] == 'detection_roi' or (effective and data['kind'] == 'detector'):
            if data['kind'] == 'detection_roi' and effective:
                continue
            left, top, right, bottom = ([round(value) for value in effective] if effective else
                                        detection_roi_bounds(data.get('params', {}), width, height))
            if effective and (left, top, right, bottom) == (0, 0, width, height):
                continue  # a version ROI covering the whole frame filters nothing
            cv2.rectangle(canvas, (left, top), (right - 1, bottom - 1), (40, 190, 255), 2)
            cv2.putText(canvas, 'Detection ROI', (left + 4, max(16, top - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 190, 255), 1, cv2.LINE_AA)
            continue
        if data['kind'] != 'custom_logic':
            continue
        schema = data['definition_snapshot'].get('params_schema', {})
        params = pixel_params(data.get('params', {}), schema, width, height)
        for key, descriptor in schema.get('properties', {}).items():
            if descriptor.get('type') == 'line' or descriptor.get('format') == 'line' or descriptor.get('ui') == 'line':
                line = params.get(key)
                if line:
                    draw = cv2.arrowedLine if 'direction' in schema.get('properties', {}) else cv2.line
                    draw(canvas, (round(line['x1']), round(line['y1'])),
                         (round(line['x2']), round(line['y2'])), (255, 180, 20), 2)
    scale = min(1., 1280 / width, 960 / height)
    if scale < 1:
        canvas = cv2.resize(canvas, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode('.jpg', canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError('無法編碼即時預覽影像')
    return encoded.tobytes()


def _run(identifier, flow, source_path, stop):
    session = _get(identifier)
    executor = capture = None
    try:
        executor = pipelines.build_executor(session['project_id'], flow, session_id=identifier,
                                            run_epoch=session['run_epoch'], stop_event=stop)
        executor.warmup()
        if stop.is_set():
            session['status'] = 'stopped'
            return
        capture = CaptureReader(source_path, is_camera=session['source']['kind'] == 'camera',
                                camera_driver=session['source'].get('driver', 'usb'))
        with api.lock:
            runtime = _runtimes.get(identifier)
            if runtime is not None:
                runtime['capture'] = capture
            if stop.is_set():
                session['status'] = 'stopped'
                return
            session.update(status='running', error=None)
            _save(session)
        last_input = time.monotonic()
        # Video files play back on their own timeline, like a camera, instead of as
        # fast as frames can be processed; slower processing simply never waits.
        pace = None if session['source']['kind'] == 'camera' else []
        while not stop.is_set():
            try:
                frame = capture.read()
            except TimeoutError:
                if time.monotonic()-last_input > 15.:
                    raise ValueError('相機或影片超過 15 秒未提供影格')
                continue
            if frame is None:
                session['status'] = 'completed'
                break
            frame_id, timestamp, image = frame
            if pace is not None:
                if not pace:
                    pace[:] = [time.monotonic(), timestamp]
                elif stop.wait(max(0., pace[0] + timestamp - pace[1] - time.monotonic())):
                    break
            last_input = time.monotonic()
            source = session['source']
            source_id = source['index'] if source['kind'] == 'camera' else source['video_id']
            result = executor.process(image, frame_id, timestamp, source=f'{source["kind"]}:{source_id}')
            jpeg = _overlay(image, result, flow)
            with api.lock:
                if stop.is_set():
                    break
                events, omitted = bounded_events(session.get('event_history', []), result['events'], session.get('events_omitted', 0))
                session.update(frame_id=frame_id, processed_frames=session['processed_frames']+1,
                               captured_frames=capture.captured_frames, dropped_frames=capture.dropped_frames,
                               last_result=result, last_frame_at=time.time(), event_history=events, events_omitted=omitted,
                               _checkpoint=copy.deepcopy(executor.states))
                _save(session)
                history = _frames.setdefault(identifier, {})
                history[frame_id] = jpeg
                while len(history) > 8:
                    del history[next(iter(history))]
                _latest[identifier] = (frame_id, jpeg)
            with _frame_ready:
                _frame_ready.notify_all()
        if stop.is_set():
            session['status'] = 'stopped'
    except Exception as exc:
        session.update(status='stopped' if stop.is_set() else 'failed',
                       error=None if stop.is_set() else str(getattr(exc, 'detail', exc)))
    finally:
        if capture is not None:
            capture.close()
            session.update(captured_frames=capture.captured_frames, dropped_frames=capture.dropped_frames)
        if executor is not None:
            executor.close()
        session['finished_at'] = time.time()
        with api.lock:
            _save(session)
            _runtimes.pop(identifier, None)
            _prune()
        with _frame_ready:
            _frame_ready.notify_all()


class Source(BaseModel):
    model_config = ConfigDict(extra='forbid')
    kind: Literal['camera', 'video']
    index: int = Field(default=0, ge=0, le=32)
    driver: Literal['usb', 'flir'] | None = None
    video_id: str | None = Field(default=None, min_length=1, max_length=128)


class StartRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    pipeline_id: str = Field(min_length=1, max_length=128)
    source: Source


class LocalVideoRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    path: str = Field(min_length=1, max_length=4096)


def _local_video_path(raw_path):
    path = Path(raw_path)
    if not path.is_absolute() or path.anchor.startswith('\\\\'):
        raise ValueError('請提供此電腦上的絕對影片路徑，不支援網路路徑或網址')
    try:
        path = path.resolve(strict=True)
        if path.anchor.startswith('\\\\') or not path.is_file():
            raise ValueError('請提供此電腦上的影片檔案，不支援網路路徑')
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError('支援 MP4、AVI、MOV、MKV 與 WebM 影片')
        if path.stat().st_size == 0:
            raise ValueError('影片檔案不可為空')
    except (OSError, RuntimeError) as exc:
        raise ValueError('找不到影片或無法讀取，請確認本機路徑與檔案權限') from exc
    return path


def _public_video(video):
    return {**{key: value for key, value in video.items() if key != 'filename'},
            'source': video.get('source', 'upload')}


@router.post('/api/projects/{pid}/realtime')
def start_session(pid, body: StartRequest):
    return start_session_work(pid,body)


def registered_video(pid,video_id):
    """Resolve only previously registered video sources belonging to this project."""
    api.load_project(pid)
    with api.db() as connection:
        row = connection.execute('SELECT body FROM realtime_videos WHERE id=? AND project_id=?', (video_id,pid)).fetchone()
    if row is None:
        raise HTTPException(404,'請先加入此專案的影片')
    video = json.loads(row['body'])
    path = (_local_video_path(video['path']) if video.get('source')=='local'
            else api.ROOT/pid/'realtime-videos'/video['filename'])
    if not path.is_file():
        raise ValueError('影片來源已移除或無法讀取')
    return video,path


def start_session_work(pid,body: StartRequest,agent_task_id: str | None = None):
    with api.lock:
        lifecycle.require_idle()
        require_idle()
        flow = pipelines.get_pipeline(pid, body.pipeline_id)
        source = body.source.model_dump(exclude_none=True)
        if source['kind'] == 'video':
            _,path = registered_video(pid,source.get('video_id'))
            source_path = str(path)
        else:
            source_path = source['index']
        identifier = api.uid()
        session = {'id': identifier, 'project_id': pid, 'pipeline_id': flow['id'], 'pipeline_version': flow['version'],
                   'status': 'starting', 'error': None, 'source': source, 'run_epoch': api.uid(),
                   'frame_id': 0, 'processed_frames': 0, 'captured_frames': 0, 'dropped_frames': 0,
                   'last_result': None, 'last_frame_at': None, 'event_history': [], 'events_omitted': 0,
                   '_checkpoint': {}, 'started_at': time.time()}
        if agent_task_id:
            from .agent_tasks import bind_work
            session['agent_task_id'] = agent_task_id
            bind_work(api,agent_task_id,'session',session)
        else:
            _save(session)
        stop = threading.Event()
        thread = threading.Thread(target=_run, args=(identifier, flow, source_path, stop), name=f'realtime-{identifier[:8]}', daemon=True)
        _runtimes[identifier] = {'stop': stop, 'thread': thread}
        try:
            thread.start()
        except Exception as exc:
            session.update(status='failed',error=f'無法啟動影片工作：{exc}',finished_at=time.time())
            _save(session)
            _runtimes.pop(identifier,None)
            raise
        return public_session(session)


@router.get('/api/realtime/sessions')
def list_sessions():
    with api.db() as connection:
        rows = connection.execute('SELECT body FROM realtime_sessions ORDER BY rowid DESC LIMIT ?', (MAX_HISTORY,)).fetchall()
    sessions = []
    for row in rows:
        session = json.loads(row['body'])
        try:
            api.load_project(session['project_id'])
        except HTTPException:
            continue
        sessions.append(public_session(session))
    return sessions


@router.get('/api/realtime/sessions/{identifier}')
def get_session(identifier):
    return public_session(_get(identifier))


@router.post('/api/realtime/sessions/{identifier}/stop')
def stop_session(identifier):
    capture = None
    with api.lock:
        session = _get(identifier)
        runtime = _runtimes.get(identifier)
        if runtime and session['status'] in ACTIVE:
            runtime['stop'].set()
            capture = runtime.get('capture')
            session['status'] = 'stopping'
            _save(session)
    if capture is not None:
        capture.close()
    return public_session(_get(identifier))


@router.get('/api/realtime/sessions/{identifier}/frame')
def frame_image(identifier, frame_id: int):
    with api.lock:
        _get(identifier)
        cached = _frames.get(identifier, {}).get(frame_id)
        if cached is None:
            raise HTTPException(409, '此影格已更新或預覽已釋放，請重新取得相符的檢測結果')
        return Response(cached, media_type='image/jpeg', headers={'Cache-Control': 'no-store', 'X-Frame-Id': str(frame_id)})


@router.get('/api/realtime/sessions/{identifier}/stream')
def frame_stream(identifier):
    """MJPEG of every processed frame as soon as it is ready; ends with the session."""
    with api.lock:
        _get(identifier)

    def frames():
        sent = None
        while True:
            with _frame_ready:
                _frame_ready.wait_for(lambda: (_latest.get(identifier) or (None,))[0] != sent
                                      or identifier not in _runtimes, timeout=1.)
            latest = _latest.get(identifier)
            if latest is not None and latest[0] != sent:
                sent = latest[0]
                yield (b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(latest[1])).encode()
                       + b'\r\n\r\n' + latest[1] + b'\r\n')
            elif identifier not in _runtimes:
                return

    return StreamingResponse(frames(), media_type='multipart/x-mixed-replace; boundary=frame',
                             headers={'Cache-Control': 'no-store'})


@router.post('/api/projects/{pid}/realtime/videos')
async def upload_video(pid, file: UploadFile = File(...)):
    api.load_project(pid)
    extension = Path(file.filename or '').suffix.lower()
    if extension not in VIDEO_EXTENSIONS:
        raise ValueError('支援 MP4、AVI、MOV、MKV 與 WebM 影片')
    directory = api.project_dir(pid) / 'realtime-videos'
    directory.mkdir(exist_ok=True)
    identifier = api.uid()
    path = directory / f'{identifier}{extension}'
    size = 0
    try:
        with path.open('wb') as target:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                target.write(chunk)
        if size == 0:
            raise ValueError('影片檔案不可為空')
        await run_in_threadpool(_validate_video, path)
        value = {'id': identifier, 'name': Path(file.filename or '').name[:200], 'filename': path.name, 'source': 'upload',
                 'size': size, 'created_at': time.time()}
        with api.db() as connection:
            connection.execute('INSERT INTO realtime_videos VALUES(?,?,?)', (identifier, pid, json.dumps(value, ensure_ascii=False)))
        return _public_video(value)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()


def _validate_video(path):
    """Reject unreadable media before registering an upload or local file."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError('無法開啟影片，請確認檔案格式與讀取權限')
        success, frame = capture.read()
        if not success or frame is None:
            raise ValueError('影片沒有可解碼的影格')
    finally:
        capture.release()


@router.post('/api/projects/{pid}/realtime/videos/local')
def add_local_video(pid, body: LocalVideoRequest):
    api.load_project(pid)
    path = _local_video_path(body.path)
    _validate_video(path)
    value = {'id': api.uid(), 'name': path.name[:200], 'path': str(path),
             'source': 'local', 'size': path.stat().st_size, 'created_at': time.time()}
    with api.db() as connection:
        connection.execute('INSERT INTO realtime_videos VALUES(?,?,?)',
                           (value['id'], pid, json.dumps(value, ensure_ascii=False)))
    return _public_video(value)


@router.get('/api/projects/{pid}/realtime/videos')
def list_videos(pid):
    api.load_project(pid)
    with api.db() as connection:
        rows = connection.execute('SELECT body FROM realtime_videos WHERE project_id=? ORDER BY rowid DESC', (pid,)).fetchall()
    return [_public_video(json.loads(row['body'])) for row in rows]


@router.delete('/api/projects/{pid}/realtime/videos/{identifier}')
def delete_video(pid, identifier):
    with api.lock:
        require_idle()
        api.load_project(pid)
        with api.db() as connection:
            row = connection.execute('SELECT body FROM realtime_videos WHERE id=? AND project_id=?', (identifier, pid)).fetchone()
            if row is None:
                raise HTTPException(404, '找不到此專案的影片')
            video = json.loads(row['body'])
            if video.get('source', 'upload') == 'upload':
                (api.project_dir(pid) / 'realtime-videos' / video['filename']).unlink(missing_ok=True)
            connection.execute('DELETE FROM realtime_videos WHERE id=? AND project_id=?', (identifier, pid))
        return {'deleted': True}
