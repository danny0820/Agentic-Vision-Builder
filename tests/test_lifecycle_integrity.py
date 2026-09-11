"""Batch provenance, cancellation publication and bounded worker recovery."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from backend import processes
from backend.contracts import Annotation
from test_lifecycle import api, lifecycle, numerical_patchcore, good, wait_job, switch, workspace


def test_all_images_test_batch_contains_only_test_split(numerical_patchcore):
    state = numerical_patchcore()
    added = []
    for index, split in enumerate(('train', 'validation', 'calibration')):
        added.append(api.add_image(state.pid, f'unused-{split}.png',
                     np.full((64, 96, 3), 75 + index, np.uint8),
                     Annotation(label='OK', split=split, group=f'new-{split}')))
    job = wait_job(state.client, state.client.post(f'/api/projects/{state.pid}/run',
                   json={'all_images': True, 'split': 'test'}))
    assert job['status'] == 'completed', job
    assert job['split'] == 'test'
    assert {source['annotation']['split'] for source in job['sources']} == {'test'}
    assert not set(added) & {source['id'] for source in job['sources']}
    assert len(job['results']) == 2


@pytest.mark.parametrize('wrong_split', ['train', 'validation', 'calibration'])
def test_explicit_test_image_cannot_be_relabelled_as_other_batch(numerical_patchcore, wrong_split):
    state = numerical_patchcore()
    response = state.client.post(f'/api/projects/{state.pid}/run',
                                json={'image_id': state.images[-1], 'split': wrong_split})
    assert response.status_code == 422, response.text


def test_all_version_backed_inference_rules_are_immutable(numerical_patchcore):
    state = numerical_patchcore()
    image_id = api.add_image(state.pid, 'new-calibration.png', np.full((64, 96, 3), 74, np.uint8),
                            Annotation(label='OK', split='calibration', group='unused-calibration'))
    job = wait_job(state.client, state.client.post(f'/api/projects/{state.pid}/run',
                   json={'image_id': image_id, 'split': 'calibration'}))
    assert job['status'] == 'completed'
    altered = {**state.rules, 'threshold': 4}
    assert state.client.post(f'/api/jobs/{job["id"]}/evaluate', json=altered).status_code == 422


def test_invalidated_calibration_cannot_recompute_official_version_metrics(numerical_patchcore):
    state = numerical_patchcore()
    job = wait_job(state.client, state.client.post(f'/api/projects/{state.pid}/run', json={'split': 'test'}))
    source = state.calibration['sources'][0]
    good(state.client.put(f'/api/projects/{state.pid}/images/{source["id"]}',
                          json={**source['annotation'], 'label': 'NG'}))
    assert good(state.client.get(f'/api/projects/{state.pid}/versions'))[0]['valid'] is False
    response = state.client.post(f'/api/jobs/{job["id"]}/evaluate', json=state.rules)
    assert response.status_code == 422, response.text


def test_cancel_cannot_interleave_with_artifact_publication(numerical_patchcore, monkeypatch):
    state = numerical_patchcore()
    entered, release = threading.Event(), threading.Event()
    calls = 0
    original_check = lifecycle.check_sources

    def gate(pid, sources):
        nonlocal calls
        original_check(pid, sources)
        calls += 1
        if calls == 2:  # Final source validation after fitting, before publication.
            entered.set()
            assert release.wait(3), 'Publication gate timed out'

    monkeypatch.setattr(lifecycle, 'check_sources', gate)
    response = state.client.post(f'/api/projects/{state.pid}/train', json={'method': 'patchcore'})
    queued = good(response)
    assert entered.wait(3)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            cancellation = executor.submit(state.client.post, f'/api/jobs/{queued["id"]}/cancel')
            try:
                cancelled = good(cancellation.result(timeout=.15))
            except TimeoutError:
                release.set()  # Atomic publication holds the lock; cancellation arrives afterward.
                cancelled = good(cancellation.result(timeout=3))
            finally:
                release.set()
        job = wait_job(state.client, state.client.get(f'/api/jobs/{queued["id"]}'))
        artifacts = good(state.client.get(f'/api/projects/{state.pid}/artifacts'))
        if cancelled.get('cancel_requested'):
            assert job['status'] == 'cancelled' and not job.get('artifact_id')
            assert len(artifacts) == 1
        else:
            assert cancelled['status'] == job['status'] == 'completed'
            assert len(artifacts) == 2
    finally:
        release.set()


def test_popen_cleanup_escalates_and_reaps_stubborn_child():
    class Child:
        def __init__(self):
            self.terminated, self.killed, self.waited = False, False, 0

        def poll(self):
            return 2 if self.killed else None

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

        def wait(self, timeout):
            self.waited += 1
            if not self.killed:
                raise subprocess.TimeoutExpired('test child', timeout)
            return 2

    child = Child()
    processes.terminate_popen(child, timeout=.01)
    assert child.terminated and child.killed and child.waited == 2


def launch_owned_stalled_worker(tmp_path):
    pytest.importorskip('psutil')
    package = tmp_path / 'backend'
    package.mkdir()
    (package / '__init__.py').write_text('', encoding='utf-8')
    (package / 'training_worker.py').write_text(
        "import sys,time\nfrom pathlib import Path\n"
        "(Path(sys.argv[-1]).parent/'started').touch()\n"
        "while True: time.sleep(.05)\n", encoding='utf-8')
    directory = tmp_path / 'runtime' / 'project' / 'job'
    directory.mkdir(parents=True)
    request = directory / 'request.json'
    request.write_text('{}', encoding='utf-8')
    child = subprocess.Popen([sys.executable, '-m', 'backend.training_worker', '--request', str(request)],
                             cwd=tmp_path, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    deadline = time.monotonic() + 5
    while not (directory / 'started').exists() and time.monotonic() < deadline:
        time.sleep(.02)
    if not (directory / 'started').exists():
        processes.terminate_popen(child)
        raise AssertionError('Owned fake worker did not start')
    return child, directory


@pytest.mark.parametrize('saved_identity', [True, False])
def test_recovery_stops_owned_orphan_even_before_pid_was_saved(tmp_path, saved_identity):
    child, directory = launch_owned_stalled_worker(tmp_path)
    try:
        job = {'kind': 'training', 'method': 'classifier'}
        if saved_identity:
            job['worker_identity'] = processes.capture_identity(child.pid)
        processes.recover_worker(directory, job)
        assert child.wait(timeout=3) is not None
        assert (directory / 'cancel').exists()
    finally:
        processes.terminate_popen(child)


def test_reused_pid_identity_is_never_terminated(tmp_path):
    pytest.importorskip('psutil')
    identity = processes.capture_identity(os.getpid())
    identity['created'] += 100  # A persisted identity from another PID lifetime.
    assert not processes.identity_alive(identity)
    processes._stop_identity(identity, tmp_path / 'request.json')
    assert processes.identity_alive(processes.capture_identity(os.getpid()))


def test_restart_reaps_orphan_before_reopening_work_slot(tmp_path):
    child, directory = launch_owned_stalled_worker(tmp_path)
    runtime = directory.parents[1]
    job = {'id': 'job', 'project_id': 'project', 'status': 'running',
           'kind': 'training', 'method': 'classifier',
           'worker_identity': processes.capture_identity(child.pid)}
    with sqlite3.connect(runtime / 'inspectflow.sqlite') as database:
        database.execute('CREATE TABLE jobs(id TEXT PRIMARY KEY,project_id TEXT,body TEXT)')
        database.execute('INSERT INTO jobs VALUES(?,?,?)', ('job', 'project', json.dumps(job)))
    try:
        code = ('from backend.main import get_job\n'
                'from backend.lifecycle import require_idle\n'
                'require_idle()\n'
                'print(get_job("job")["status"])\n')
        restarted = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).resolve().parents[1],
                                   env={**os.environ, 'INSPECTFLOW_DATA': str(runtime)},
                                   capture_output=True, text=True, timeout=10,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        assert restarted.returncode == 0, restarted.stderr
        assert restarted.stdout.strip() == 'failed'
        assert child.wait(timeout=1) is not None
    finally:
        processes.terminate_popen(child)


def test_parent_monitor_hard_stops_its_own_unresponsive_worker(tmp_path):
    pytest.importorskip('psutil')
    request = {'parent_identity': {'pid': 2_000_000_000, 'created': 0, 'executable': sys.executable},
               'worker_identity_path': str(tmp_path / 'identity.json'), 'cancel_path': str(tmp_path / 'cancel')}
    request_path = tmp_path / 'request.json'
    request_path.write_text(json.dumps(request), encoding='utf-8')
    code = ('import json,sys,time\nfrom backend.processes import monitor_worker\n'
            'stop=monitor_worker(json.load(open(sys.argv[1])))\n'
            'while True: time.sleep(.05)\n')
    child = subprocess.Popen([sys.executable, '-c', code, str(request_path)],
                             cwd=Path(__file__).resolve().parents[1],
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        assert child.wait(timeout=5) == 2
        assert (tmp_path / 'cancel').is_file() and (tmp_path / 'identity.json').is_file()
    finally:
        processes.terminate_popen(child)
