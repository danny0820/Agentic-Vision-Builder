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


def stop_test_process(process):
    """Clean the test process and Windows virtual-environment redirector children."""
    try:
        tracked = [*reversed(process.children(recursive=True)), process]
    except psutil.NoSuchProcess:
        return
    for child in tracked:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(tracked, timeout=5)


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
    for process in psutil.process_iter(['cwd']):
        try:
            if process.info['cwd'] == str(project):
                stop_test_process(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def manager(project):
    assert hasattr(service, 'Service')
    return service.Service(project)


def fake_build_tools(station, monkeypatch, *, fail=False):
    tools = station / 'fake-bin'
    tools.mkdir()
    for name in ('npm', 'npx'):
        if os.name == 'nt':
            path = tools / f'{name}.cmd'
            body = '@echo off\n'
            if name == 'npm':
                body += ('if "%~2"=="build:local" (\n'
                         '  mkdir dist\n'
                         f'  echo {"partial" if fail else "rebuilt"}> dist/new\n'
                         f'  exit /b {7 if fail else 0}\n)\n')
            path.write_text(body + 'exit /b 0\n')
        else:
            path = tools / name
            body = '#!/bin/sh\n'
            if name == 'npm':
                body += ('if [ "$2" = "build:local" ]; then mkdir -p dist; '
                         f'echo {"partial" if fail else "rebuilt"} > dist/new; '
                         f'exit {7 if fail else 0}; fi\n')
            path.write_text(body + 'exit 0\n')
            path.chmod(0o755)
    monkeypatch.setenv('PATH', str(tools) + os.pathsep + os.environ['PATH'])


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
    process = psutil.Process(other.pid)
    try:
        (station / 'data/inspectflow.pid').write_text(str(other.pid))
        manager(station).stop()
        assert other.poll() is None
    finally:
        stop_test_process(process)
        other.wait(timeout=5)


@pytest.mark.parametrize('field', ['created', 'executable'])
def test_stale_child_identity_is_never_terminated(station, field):
    other = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], cwd=station)
    process = psutil.Process(other.pid)
    try:
        saved = service.identity(process)
        saved[field] = saved[field] + 1 if field == 'created' else 'another-executable'
        managed = manager(station)
        managed.record.write_text(json.dumps({'children': [saved]}))
        managed.stop()
        assert other.poll() is None
    finally:
        stop_test_process(process)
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
    fake_build_tools(station, monkeypatch, fail=True)
    (station / 'dist').mkdir()
    (station / 'dist/previous').write_text('previous frontend')
    with pytest.raises(subprocess.CalledProcessError) as failure:
        manager(station).deploy()
    assert failure.value.returncode == 7
    assert (station / 'dist/previous').read_text() == 'previous frontend'
    assert not (station / 'dist/new').exists()


def test_control_lock_rejects_concurrent_operations(station):
    managed = manager(station)
    with managed.lock():
        with pytest.raises(RuntimeError, match='執行'):
            with manager(station).lock():
                pass


def test_control_lock_blocks_other_processes_and_releases(station):
    script = ('from pathlib import Path\n'
              'import sys\n'
              'from scripts.service import Service\n'
              'with Service(Path(sys.argv[1])).lock():\n'
              '    pass\n')
    command = [sys.executable, '-c', script, str(station)]
    with manager(station).lock():
        blocked = subprocess.run(command, capture_output=True, timeout=10)
        assert blocked.returncode != 0
        assert b'RuntimeError' in blocked.stderr
    assert subprocess.run(command, capture_output=True, timeout=10).returncode == 0


def test_logs_show_recent_output_and_follow_new_lines(station):
    managed = manager(station)
    managed.log.parent.mkdir(parents=True)
    managed.log.write_text(''.join(f'line-{i}\n' for i in range(100)), encoding='utf-8')
    output = station / 'read-log.txt'
    script = ('from pathlib import Path; import sys; from scripts.service import Service; '
              'Service(Path(sys.argv[1])).logs()')
    with output.open('wb') as handle:
        child = subprocess.Popen([sys.executable, '-c', script, str(station)],
                                 stdout=handle, stderr=subprocess.STDOUT)
        process = psutil.Process(child.pid)
        try:
            deadline = time.monotonic() + 5
            while 'line-99' not in output.read_text() and time.monotonic() < deadline:
                time.sleep(.05)
            initial = output.read_text()
            assert 'line-99\n' in initial
            assert 'line-20\n' in initial
            assert 'line-19\n' not in initial
            with managed.log.open('a', encoding='utf-8') as log:
                log.write('new-line\n')
            deadline = time.monotonic() + 5
            while 'new-line' not in output.read_text() and time.monotonic() < deadline:
                time.sleep(.05)
            assert 'new-line\n' in output.read_text()
            managed.log.write_text('replacement\n', encoding='utf-8')
            deadline = time.monotonic() + 5
            while 'replacement' not in output.read_text() and time.monotonic() < deadline:
                time.sleep(.05)
            assert 'replacement\n' in output.read_text()
        finally:
            stop_test_process(process)
            child.wait(timeout=5)


def test_existing_health_endpoint_cannot_fake_new_launcher_readiness(station):
    old = subprocess.Popen([sys.executable, 'scripts/launch.py'], cwd=station)
    process = psutil.Process(old.pid)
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
        stop_test_process(process)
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


def test_legacy_nested_backend_keeps_its_running_job_guard(station):
    (station / 'data-a').mkdir()
    with sqlite3.connect(station / 'data-a/inspectflow.sqlite') as con:
        con.execute('CREATE TABLE jobs(body TEXT)')
        con.execute('INSERT INTO jobs VALUES (?)', (json.dumps({'status': 'running'}),))
    (station / 'worker.py').write_text(
        'import os, subprocess, sys, time\n'
        'from pathlib import Path\n'
        'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", '
        '"backend.main:app"], env={**os.environ, "INSPECTFLOW_DATA": "data-a"})\n'
        'Path("backend.pid").write_text(str(child.pid))\n'
        'time.sleep(60)\n')
    script = station / 'scripts/launch.py'
    script.write_text(script.read_text().replace('server.serve_forever()',
        'import subprocess, sys\n'
        'child = subprocess.Popen([sys.executable, "worker.py"])\n'
        'server.serve_forever()'))
    legacy = subprocess.Popen([sys.executable, 'scripts/launch.py', '--production'], cwd=station)
    managed = manager(station)
    try:
        deadline = time.monotonic() + 5
        while not (station / 'backend.pid').exists() and time.monotonic() < deadline:
            time.sleep(.05)
        assert (station / 'backend.pid').exists()
        with pytest.raises(RuntimeError, match='--force'):
            managed.stop()
        assert managed.status()['running']
    finally:
        managed.stop(force=True)
        legacy.wait(timeout=5)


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
        launcher = psutil.Process(pid)
        launcher.kill()
        deadline = time.monotonic() + 5
        while service.living(launcher) and time.monotonic() < deadline:
            time.sleep(.05)
        managed.stop()
        assert not service.living(child)
    finally:
        if service.living(child):
            child.kill()
            child.wait(timeout=5)


def test_crashed_launcher_cleanup_includes_later_descendants(station):
    (station / 'worker.py').write_text(
        'import subprocess, sys, time\n'
        'from pathlib import Path\n'
        'while not Path("spawn").exists(): time.sleep(.05)\n'
        'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
        'Path("late-child.pid").write_text(str(child.pid))\n'
        'time.sleep(60)\n')
    script = station / 'scripts/launch.py'
    script.write_text(script.read_text().replace('import signal, os, json',
        'import signal, os, json, subprocess, sys').replace('        self.send_response(200)',
        '        if self.path == "/spawn":\n'
        '            Path("spawn").touch()\n'
        '        self.send_response(200)').replace('server.serve_forever()',
        'worker = subprocess.Popen([sys.executable, "worker.py"])\n'
        'server.serve_forever()'))
    managed = manager(station)
    launcher = psutil.Process(managed.start(timeout=5))
    assert service.alive(f'{managed.url}/spawn')
    deadline = time.monotonic() + 5
    while not (station / 'late-child.pid').exists() and time.monotonic() < deadline:
        time.sleep(.05)
    child = psutil.Process(int((station / 'late-child.pid').read_text()))
    try:
        assert child.pid not in {item['pid'] for item in managed._record()['children']}
        launcher.kill()
        deadline = time.monotonic() + 5
        while service.living(launcher) and time.monotonic() < deadline:
            time.sleep(.05)
        managed.stop()
        assert not service.living(child)
    finally:
        stop_test_process(child)


def test_restart_releases_owned_process_tree_and_preserves_unrelated_process(station):
    script = station / 'scripts/launch.py'
    script.write_text(script.read_text().replace('server.serve_forever()',
        'import subprocess, sys\n'
        'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
        'server.serve_forever()'))
    unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    unrelated_process = psutil.Process(unrelated.pid)
    managed = manager(station)
    try:
        first = psutil.Process(managed.start(timeout=5))
        descendants = first.children(recursive=True)
        assert descendants
        managed.stop()
        assert not service.living(first)
        assert all(not service.living(child) for child in descendants)
        second = managed.start(timeout=5)
        assert second != first.pid
        assert managed.status()['healthy']
        managed.stop()
        assert unrelated.poll() is None
    finally:
        managed.stop(force=True)
        stop_test_process(unrelated_process)
        unrelated.wait(timeout=5)


def test_successful_deploy_builds_starts_and_preserves_previous_output(station, monkeypatch):
    fake_build_tools(station, monkeypatch)
    (station / 'dist').mkdir()
    (station / 'dist/previous').write_text('previous frontend')
    managed = manager(station)
    managed.deploy()
    assert managed.status()['healthy']
    assert (station / 'dist/new').read_text().strip() == 'rebuilt'
    assert len(list((station / 'data/deployment-backups').glob('dist-*/previous'))) == 1
    managed.stop()
