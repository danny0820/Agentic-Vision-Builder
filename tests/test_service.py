import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import time

import psutil
import pytest

from scripts import service


@pytest.fixture
def station(tmp_path, monkeypatch):
    monkeypatch.delenv("INSPECTFLOW_DATA", raising=False)
    project = tmp_path / 'station with spaces'
    (project / 'scripts').mkdir(parents=True)
    (project / 'data').mkdir()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    (project / '.env').write_text(f'INSPECTFLOW_PUBLIC_URL=http://127.0.0.1:{port}\n')
    (project / 'scripts/launch.py').write_text(f'''
import signal, os, json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{{"status":"ok"}}')
    def log_message(self, *args): pass
server = HTTPServer(('127.0.0.1', {port}), Handler)
signal.signal(signal.SIGTERM, lambda *_: exit(0))
if os.getenv('INSPECTFLOW_READY_FILE'):
    Path(os.environ['INSPECTFLOW_READY_FILE']).write_text(json.dumps({{'pid': os.getpid()}}))
server.serve_forever()
''')
    yield project
    for process in psutil.process_iter(['cwd', 'cmdline']):
        try:
            if process.info['cwd'] == str(project) and '--production' in (process.info['cmdline'] or []):
                process.kill()
                process.wait(timeout=5)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def manager(project):
    assert hasattr(service, 'Service')
    return service.Service(project)


def test_start_is_idempotent_and_stop_releases_service(station):
    managed = manager(station)
    first = managed.start(timeout=5)
    assert first > 0
    assert managed.status()['healthy']
    assert managed.start(timeout=5) == first
    managed.stop()
    assert not managed.status()['running']
    managed.stop()


def test_unrelated_pid_is_never_terminated(station):
    other = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    try:
        (station / 'data/inspectflow.pid').write_text(str(other.pid))
        manager(station).stop()
        assert other.poll() is None
    finally:
        other.terminate()
        other.wait(timeout=5)


def test_legacy_launcher_without_pid_file_can_be_stopped(station):
    child = subprocess.Popen([sys.executable, 'scripts/launch.py', '--production', '--no-browser'], cwd=station)
    try:
        time.sleep(.2)
        managed = manager(station)
        assert managed.status()['running']
        managed.stop()
        child.wait(timeout=5)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_running_jobs_require_explicit_force(station):
    managed = manager(station)
    managed.start(timeout=5)
    with sqlite3.connect(station / 'data/inspectflow.sqlite') as con:
        con.execute('CREATE TABLE jobs(body TEXT)')
        con.execute('INSERT INTO jobs VALUES (?)', (json.dumps({'id': 'busy', 'status': 'running'}),))
    with pytest.raises(RuntimeError, match='--force'):
        managed.stop()
    assert managed.status()['running']
    managed.stop(force=True)
    assert not managed.status()['running']


def test_failed_start_does_not_leave_pid_record(station):
    (station / 'scripts/launch.py').write_text('raise SystemExit(2)\n')
    with pytest.raises(RuntimeError):
        manager(station).start(timeout=2)
    assert not (station / 'data/inspectflow.pid').exists()


def test_realtime_camera_session_prevents_unforced_service_stop(station):
    managed = manager(station)
    managed.start(timeout=5)
    with sqlite3.connect(station / 'data/inspectflow.sqlite') as con:
        con.execute('CREATE TABLE jobs(body TEXT)')
        con.execute('CREATE TABLE realtime_sessions(body TEXT)')
        con.execute('INSERT INTO realtime_sessions VALUES (?)',
                    (json.dumps({'id': 'camera', 'status': 'running'}),))
    with pytest.raises(RuntimeError, match='--force'):
        managed.stop()
    assert managed.status()['running']
    managed.stop(force=True)


def test_failed_build_restores_previous_frontend(station, monkeypatch):
    tools = station / 'fake-bin'
    tools.mkdir()
    for name in ('npm', 'npx'):
        path = tools / name
        path.write_text('#!/bin/sh\n' + ('if [ "$2" = "build:local" ]; then mkdir -p dist; echo partial > dist/new; exit 7; fi\nexit 0\n' if name == 'npm' else 'exit 0\n'))
        path.chmod(0o755)
    monkeypatch.setenv('PATH', str(tools) + os.pathsep + os.environ['PATH'])
    (station / 'dist').mkdir()
    (station / 'dist/previous').write_text('previous frontend')
    with pytest.raises((RuntimeError, subprocess.CalledProcessError)):
        manager(station).deploy()
    assert (station / 'dist/previous').read_text() == 'previous frontend'
    assert not (station / 'dist/new').exists()


def test_control_lock_rejects_concurrent_operations(station):
    managed = manager(station)
    with managed.lock():
        with pytest.raises(RuntimeError, match='執行'):
            with manager(station).lock():
                pass


def test_existing_health_endpoint_cannot_fake_new_launcher_readiness(station):
    old = subprocess.Popen([sys.executable, 'scripts/launch.py'], cwd=station)
    try:
        managed = manager(station)
        deadline = time.monotonic() + 5
        while not service.alive(f'{managed.url}/api/health', True) and time.monotonic() < deadline:
            time.sleep(.05)
        (station / 'scripts/launch.py').write_text('import time; time.sleep(.5); raise SystemExit(2)\n')
        with pytest.raises(RuntimeError):
            managed.start(timeout=2)
        assert old.poll() is None
    finally:
        old.terminate()
        old.wait(timeout=5)


def test_changed_dotenv_does_not_hide_running_jobs(station):
    env = station / '.env'
    env.write_text(env.read_text() + 'INSPECTFLOW_DATA=data-a\n')
    managed = manager(station)
    managed.start(timeout=5)
    (station / 'data-a').mkdir()
    with sqlite3.connect(station / 'data-a/inspectflow.sqlite') as con:
        con.execute('CREATE TABLE jobs(body TEXT)')
        con.execute('INSERT INTO jobs VALUES (?)', (json.dumps({'id': 'busy', 'status': 'running'}),))
    env.write_text(env.read_text().replace('data-a', 'data-b'))
    with pytest.raises(RuntimeError, match='--force'):
        manager(station).stop()
    assert managed.status()['running']
    managed.stop(force=True)


def test_stop_cleans_tracked_child_after_launcher_crashes(station):
    script = station / 'scripts/launch.py'
    script.write_text(script.read_text().replace('server.serve_forever()',
        'import subprocess, sys\n'
        'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
        'Path("child.pid").write_text(str(child.pid))\n'
        'server.serve_forever()'))
    managed = manager(station)
    pid = managed.start(timeout=5)
    child = psutil.Process(int((station / 'child.pid').read_text()))
    try:
        psutil.Process(pid).kill()
        deadline = time.monotonic() + 5
        while service.living(psutil.Process(pid)) and time.monotonic() < deadline:
            time.sleep(.05)
        managed.stop()
        assert not service.living(child)
    finally:
        if service.living(child):
            child.kill()
            child.wait(timeout=5)


def test_successful_deploy_builds_starts_and_preserves_previous_output(station, monkeypatch):
    tools = station / 'fake-bin'
    tools.mkdir()
    for name in ('npm', 'npx'):
        path = tools / name
        path.write_text('#!/bin/sh\n' + ('if [ "$2" = "build:local" ]; then mkdir -p dist; echo rebuilt > dist/new; fi\n' if name == 'npm' else 'exit 0\n'))
        path.chmod(0o755)
    monkeypatch.setenv('PATH', str(tools) + os.pathsep + os.environ['PATH'])
    (station / 'dist').mkdir()
    (station / 'dist/previous').write_text('previous frontend')
    managed = manager(station)
    managed.deploy()
    assert managed.status()['healthy']
    assert (station / 'dist/new').read_text().strip() == 'rebuilt'
    assert len(list((station / 'data/deployment-backups').glob('dist-*/previous'))) == 1
    managed.stop()
