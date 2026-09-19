"""Live lifecycle tests use generated video, not a simulated inspection model."""
import time
import threading

import cv2
import numpy as np
import pytest

from backend import realtime
from test_lifecycle import api, good, workspace


def test_video_capture_preserves_frames_and_releases_process(tmp_path):
    path = tmp_path / 'capture.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10., (32, 24))
    assert writer.isOpened()
    for index in range(6):
        writer.write(np.full((24, 32, 3), index * 30, dtype=np.uint8))
    writer.release()
    capture = realtime.CaptureReader(str(path), is_camera=False)
    try:
        received = []
        while True:
            item = capture.read(timeout=5.)
            if item is None:
                break
            received.append(item)
            time.sleep(.02)
        assert [item[0] for item in received] == [1, 2, 3, 4, 5, 6]
        assert [item[1] for item in received] == pytest.approx([0., .1, .2, .3, .4, .5])
        assert received[0][2].shape == (24, 32, 3)
        assert capture.dropped_frames == 0
    finally:
        capture.close()
    assert not capture.process.is_alive()


def test_failed_source_is_explicit_and_capture_process_is_cleaned(tmp_path):
    capture = realtime.CaptureReader(str(tmp_path / 'missing.avi'), is_camera=False)
    try:
        with pytest.raises(ValueError, match='無法開啟'):
            capture.read(timeout=5.)
    finally:
        capture.close()
    assert not capture.process.is_alive()


def test_session_public_snapshot_excludes_private_state_and_marks_stale():
    value = {'id': 'session', 'status': 'failed', 'error': 'lost camera',
             'last_result': {'frame': {'frame_id': 7}}, 'frame_id': 7,
             '_checkpoint': {'private': True}, 'started_at': time.time()-1}
    public = realtime.public_session(value)
    assert public['stale'] is True
    assert '_checkpoint' not in public
    assert public['preview_url'].endswith('/frame?frame_id=7')


def test_event_review_history_has_byte_and_count_bounds_with_omission_count():
    events = [{'id': index, 'value': 'x' * 100000} for index in range(3)]
    retained, omitted = realtime.bounded_events(events[:2], events[2:])
    assert [event['id'] for event in retained] == [1, 2]
    assert omitted == 1
    retained, omitted = realtime.bounded_events(retained, [{'id': 3, 'value': 'x' * 300000}], omitted)
    assert [event['id'] for event in retained] == [1, 2]
    assert omitted == 2
    retained, omitted = realtime.bounded_events([], [{'id': index} for index in range(300)])
    assert len(retained) == 256 and retained[0]['id'] == 44 and omitted == 44


def test_video_session_executes_saved_custom_code_and_keeps_atomic_checkpoint(workspace, tmp_path):
    from backend import custom_runner
    if not custom_runner.runner_status()['ready']:
        pytest.skip('Real isolation backend unavailable; no host execution fallback')
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'Real video'}))['id']
    definition = good(client.post('/api/custom-nodes', json={
        'name': 'frame recorder', 'code': '''def run(payload, state, params):
    count = state.get("frames", 0) + 1
    return {"outputs": {"time": payload["frame"]["timestamp"]}, "state": {"frames": count},
            "events": [{"kind": "observed"}], "metrics": {"frames": count}}
'''}))
    nodes = [{'id': 'source', 'position': {'x': 0, 'y': 0}, 'data': {'kind': 'input'}},
             {'id': 'logic', 'position': {'x': 250, 'y': 0}, 'data': {'kind': 'custom_logic',
              'definition_id': definition['id'], 'definition_version': 1}},
             {'id': 'result', 'position': {'x': 500, 'y': 0}, 'data': {'kind': 'result'}}]
    saved = good(client.post(f'/api/projects/{pid}/pipelines', json={'name': 'User graph', 'nodes': nodes,
        'edges': [{'id': 'a', 'source': 'source', 'target': 'logic'}, {'id': 'b', 'source': 'logic', 'target': 'result'}]}))
    path = tmp_path / 'session.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10., (32, 24))
    assert writer.isOpened()
    for index in range(6):
        writer.write(np.full((24, 32, 3), index * 30, dtype=np.uint8))
    writer.release()
    uploaded = good(client.post(f'/api/projects/{pid}/realtime/videos', files={'file': ('session.avi', path.read_bytes(), 'video/x-msvideo')}))
    request = {'pipeline_id': saved['id'], 'source': {'kind': 'video', 'video_id': uploaded['id']}}
    started = good(client.post(f'/api/projects/{pid}/realtime', json=request))
    second = client.post(f'/api/projects/{pid}/realtime', json=request)
    assert second.status_code == 409
    deadline = time.monotonic()+15
    session = started
    while session['status'] in realtime.ACTIVE and time.monotonic() < deadline:
        time.sleep(.03)
        session = good(client.get(f'/api/realtime/sessions/{started["id"]}'))
    assert session['status'] == 'completed', session
    assert session['processed_frames'] == 6
    assert session['dropped_frames'] == 0
    assert session['last_result']['metrics']['logic']['frames'] == 6
    assert session['last_result']['outputs']['logic']['time'] == pytest.approx(.5)
    assert session['last_result']['frame']['source'] == f'video:{uploaded["id"]}'
    assert len(session['event_history']) == 6
    assert '_checkpoint' not in session
    assert realtime._get(started['id'])['_checkpoint'] == {'logic': {'frames': 6}}
    preview = client.get(session['preview_url'])
    assert preview.status_code == 200 and preview.headers['x-frame-id'] == '6'
    assert client.get(f'/api/realtime/sessions/{started["id"]}/frame?frame_id=999').status_code == 409
    previous = client.get(f'/api/realtime/sessions/{started["id"]}/frame?frame_id=1')
    assert previous.status_code == 200 and previous.headers['x-frame-id'] == '1'
    # Restart uses a new identity domain and fresh user-node state.
    restarted = good(client.post(f'/api/projects/{pid}/realtime', json=request))
    assert restarted['run_epoch'] != started['run_epoch']
    assert restarted['last_result'] is None
    stopped = good(client.post(f'/api/realtime/sessions/{restarted["id"]}/stop'))
    assert stopped['status'] in {'stopping', 'stopped'}
    deadline = time.monotonic()+10
    while stopped['status'] in realtime.ACTIVE and time.monotonic() < deadline:
        time.sleep(.03)
        stopped = good(client.get(f'/api/realtime/sessions/{restarted["id"]}'))
    assert stopped['status'] == 'stopped'
    assert restarted['id'] not in realtime._runtimes


def test_stop_releases_capture_while_one_inference_call_is_still_in_flight(workspace, tmp_path, monkeypatch):
    from backend import pipelines
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'Stop capture'}))['id']
    saved = good(client.post(f'/api/projects/{pid}/pipelines', json={
        'name': 'hand connected source',
        'nodes': [{'id': 'input', 'position': {'x': 0, 'y': 0}, 'data': {'kind': 'input'}},
                  {'id': 'result', 'position': {'x': 250, 'y': 0}, 'data': {'kind': 'result'}}],
        'edges': [{'id': 'edge', 'source': 'input', 'target': 'result'}]}))
    path = tmp_path / 'stop.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10., (32, 24))
    assert writer.isOpened()
    for _ in range(10):
        writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
    writer.release()
    uploaded = good(client.post(f'/api/projects/{pid}/realtime/videos', files={'file': ('stop.avi', path.read_bytes())}))
    entered = threading.Event()
    release = threading.Event()
    original = pipelines.PipelineExecutor.process

    def slow_external_call(self, *args, **kwargs):
        entered.set()
        assert release.wait(10), 'test failed to release in-flight work'
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pipelines.PipelineExecutor, 'process', slow_external_call)
    started = good(client.post(f'/api/projects/{pid}/realtime', json={
        'pipeline_id': saved['id'], 'source': {'kind': 'video', 'video_id': uploaded['id']}}))
    try:
        assert entered.wait(5), 'real video did not reach inference'
        capture = realtime._runtimes[started['id']]['capture']
        stopped = good(client.post(f'/api/realtime/sessions/{started["id"]}/stop'))
        assert stopped['status'] == 'stopping'
        assert not capture.process.is_alive()
        assert stopped['last_result'] is None
    finally:
        release.set()
        deadline = time.monotonic()+10
        while started['id'] in realtime._runtimes and time.monotonic() < deadline:
            time.sleep(.02)
    assert good(client.get(f'/api/realtime/sessions/{started["id"]}'))['status'] == 'stopped'
