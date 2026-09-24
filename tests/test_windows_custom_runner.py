"""Real Windows kernel isolation; these tests must not skip missing isolation."""

import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

import pytest

from backend.custom_nodes import validate_definition
from backend.custom_runner import CustomRunner, runner_status


pytestmark = pytest.mark.skipif(os.name != 'nt', reason='Windows LPAC integration')


def node(body):
    return validate_definition({'name': 'Windows isolation probe', 'code': body})


def test_windows_runner_starts_and_preserves_custom_node_abi():
    status = runner_status()
    assert status['ready'], status
    assert status['backend'] == 'windows-appcontainer'
    definition = node('''def run(payload, state, params):
    import math
    total = state.get('total', 0) + math.sqrt(payload['value'])
    return {'outputs': {'total': total}, 'state': {'total': total},
            'events': [], 'metrics': {}}
''')
    with CustomRunner() as runner:
        first = runner.run(definition, {'value': 9}, {}, {})
        second = runner.run(definition, {'value': 16}, first['state'], {})
    assert second['outputs'] == {'total': 7}


def test_windows_runner_cannot_read_canary_inherit_secret_write_or_spawn(tmp_path, monkeypatch):
    secret = tmp_path / '.env'
    secret.write_text('test-canary-not-a-real-secret', encoding='utf-8')
    monkeypatch.setenv('INSPECTFLOW_SECRET_CANARY', 'must-not-be-inherited')
    definition = node('''def run(payload, state, params):
    import os, pathlib, subprocess, sys, tempfile
    result = {'env': os.environ.get('INSPECTFLOW_SECRET_CANARY')}
    try:
        pathlib.Path(payload['secret']).read_text()
        result['read'] = True
    except OSError:
        result['read'] = False
    for name, path in [('host_write', payload['write']),
                       ('runtime_write', str(pathlib.Path(sys.executable).with_name('escape.txt')))]:
        try:
            pathlib.Path(path).write_text('escape')
            result[name] = True
        except OSError:
            result[name] = False
    try:
        subprocess.run([sys.executable, '-I', '-S', '-c', 'pass'], check=True)
        result['spawn'] = True
    except OSError:
        result['spawn'] = False
    return {'outputs': result, 'state': {}, 'events': [], 'metrics': {}}
''')
    with CustomRunner() as runner:
        result = runner.run(definition, {'secret': str(secret),
                            'write': str(tmp_path / 'escape.txt')}, {}, {})
    assert result['outputs'] == {'env': None, 'read': False, 'host_write': False,
                                 'runtime_write': False, 'spawn': False}
    assert not (tmp_path / 'escape.txt').exists()


def test_windows_runner_cannot_connect_to_live_loopback_listener():
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        definition = node('''def run(payload, state, params):
    import socket
    connected = False
    try:
        with socket.create_connection(('127.0.0.1', payload['port']), timeout=.3):
            connected = True
    except OSError:
        pass
    return {'outputs': {'connected': connected}, 'state': {}, 'events': [], 'metrics': {}}
''')
        with CustomRunner() as runner:
            result = runner.run(definition, {'port': listener.getsockname()[1]}, {}, {})
    assert result['outputs']['connected'] is False


def test_windows_runner_deadline_kills_worker_and_preserves_caller_state():
    definition = node('''def run(payload, state, params):
    state['value'] = 999
    while True:
        pass
''')
    state = {'value': 1}
    with CustomRunner(timeout=.2) as runner:
        process = runner.process
        started = time.monotonic()
        with pytest.raises(ValueError, match='timeout|逾時'):
            runner.run(definition, {}, state, {})
        assert time.monotonic() - started < 1.5
        assert process.poll() is not None
        assert state == {'value': 1}


def test_windows_runner_memory_limit_is_enforced():
    definition = node('''def run(payload, state, params):
    memory_error = False
    try:
        huge = bytearray(512 * 1024 * 1024)
    except MemoryError:
        memory_error = True
    return {'outputs': {'memory_error': memory_error}, 'state': {}, 'events': [], 'metrics': {}}
''')
    with CustomRunner() as runner:
        result = runner.run(definition, {}, {}, {})
    assert result['outputs']['memory_error'] is True


def test_windows_runner_roundtrips_chinese_and_emoji():
    definition = node('''def run(payload, state, params):
    return {'outputs': {'文字': payload['文字'] + '🙂'}, 'state': {}, 'events': [], 'metrics': {}}
''')
    with CustomRunner() as runner:
        result = runner.run(definition, {'文字': '瑕疵檢測'}, {}, {})
    assert result['outputs'] == {'文字': '瑕疵檢測🙂'}


def test_windows_runner_cannot_write_profile_or_registry(tmp_path):
    import winreg
    key_name = 'Software\\InspectFlowIsolationCanary'
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key_name) as key:
        winreg.SetValueEx(key, 'canary', 0, winreg.REG_SZ, 'not-a-real-secret')
    definition = node('''def run(payload, state, params):
    import ctypes, os, pathlib, winreg
    from ctypes import wintypes
    result = {}
    for name in ('TEMP', 'TMP', 'LOCALAPPDATA', 'APPDATA', 'USERPROFILE'):
        try:
            (pathlib.Path(os.environ[name]) / 'escape.txt').write_text('escape')
            result[name] = True
        except OSError:
            result[name] = False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, payload['key']) as key:
            winreg.QueryValueEx(key, 'canary')
        result['registry_read'] = True
    except OSError:
        result['registry_read'] = False
    try:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, payload['key'] + '\\\\escape'):
            pass
        result['registry_write'] = True
    except OSError:
        result['registry_write'] = False
    userenv = ctypes.WinDLL('userenv')
    userenv.GetAppContainerRegistryLocation.argtypes = [wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    handle = wintypes.HANDLE()
    error = userenv.GetAppContainerRegistryLocation(0x2001f, ctypes.byref(handle))
    result['profile_registry_write'] = False
    if error == 0:
        try:
            winreg.SetValueEx(handle.value, 'InspectFlowProbe', 0, winreg.REG_SZ, 'canary')
            result['profile_registry_write'] = True
            winreg.DeleteValue(handle.value, 'InspectFlowProbe')
        except OSError:
            pass
        finally:
            winreg.CloseKey(handle.value)
    return {'outputs': result, 'state': {}, 'events': [], 'metrics': {}}
''')
    try:
        with CustomRunner() as runner:
            result = runner.run(definition, {'key': key_name}, {}, {})
        assert result['outputs'] == {name: False for name in (
            'TEMP', 'TMP', 'LOCALAPPDATA', 'APPDATA', 'USERPROFILE',
            'registry_read', 'registry_write', 'profile_registry_write')}
    finally:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key_name)


def test_windows_worker_rejects_execution_without_kernel_sandbox():
    from backend import windows_custom_runner as windows
    sid, sid_text = windows._sid()
    try:
        stage = windows._runtime(sid_text)
    finally:
        windows._security.FreeSid(sid)
    completed = subprocess.run([str(stage / 'python.exe'), '-I', '-S', '-B', '-X', 'utf8',
                                str(stage / 'custom_worker.py')],
                               input=b'', capture_output=True, timeout=5)
    assert completed.returncode != 0
    assert b'"ready": true' not in completed.stdout
    assert b'AppContainer' in completed.stderr


def test_windows_runner_rejects_regular_appcontainer_before_user_code(monkeypatch):
    import ctypes
    from ctypes import wintypes
    from backend import windows_custom_runner as windows
    original = windows._kernel.UpdateProcThreadAttribute

    def remove_lpac(attributes, flags, kind, value, size, previous, returned):
        if kind == 0x2000f:
            ctypes.cast(value, ctypes.POINTER(wintypes.DWORD)).contents.value = 0
        return original(attributes, flags, kind, value, size, previous, returned)

    monkeypatch.setattr(windows._kernel, 'UpdateProcThreadAttribute', remove_lpac)
    with pytest.raises(ValueError, match='LPAC'):
        CustomRunner()


def test_windows_runner_blocked_writer_timeout_cleans_threads():
    before = {thread.ident for thread in threading.enumerate()}
    definition = node('''def run(payload, state, params):
    import json, os, time
    result = {'outputs': {}, 'state': {}, 'events': [], 'metrics': {}}
    os.write(1, (json.dumps({'ok': True, 'result': result}) + '\\n').encode())
    time.sleep(2)
    return result
''')
    with CustomRunner(timeout=.2) as runner:
        runner.run(definition, {}, {}, {})
        started = time.monotonic()
        with pytest.raises(ValueError, match='timeout|逾時'):
            runner.run(definition, {'large': 'x' * 200000}, {}, {})
        assert time.monotonic() - started < 1.5
    assert not [thread for thread in threading.enumerate()
                if thread.ident not in before and thread.name.startswith('custom-node-')]


def test_windows_runtime_detects_cached_code_tampering(tmp_path, monkeypatch):
    from backend import windows_custom_runner as windows
    monkeypatch.setenv('INSPECTFLOW_DATA', str(tmp_path))
    sid, sid_text = windows._sid()
    try:
        stage = windows._runtime(sid_text)
        worker = stage / 'custom_worker.py'
        worker.write_text(worker.read_text(encoding='utf-8') + '\n# changed\n', encoding='utf-8')
        with pytest.raises(ValueError, match='完整性|integrity'):
            CustomRunner()
    finally:
        windows._security.FreeSid(sid)


def test_windows_runtime_rejects_configured_junction(tmp_path, monkeypatch):
    real = tmp_path / 'real'
    real.mkdir()
    junction = tmp_path / 'junction'
    subprocess.run(['cmd.exe', '/c', 'mklink', '/J', str(junction), str(real)],
                   capture_output=True, check=True)
    try:
        monkeypatch.setenv('INSPECTFLOW_DATA', str(junction))
        with pytest.raises(ValueError, match='junction|reparse'):
            CustomRunner()
        assert not (real / 'custom-python').exists()
    finally:
        junction.rmdir()


def test_windows_close_releases_job_even_when_explicit_stop_fails():
    import io
    import queue
    from types import SimpleNamespace
    from backend.windows_custom_runner import WindowsCustomRunner
    released = []

    def failed_stop():
        raise OSError('termination API failed')

    streams = [io.BytesIO() for _ in range(3)]
    runner = object.__new__(WindowsCustomRunner)
    runner.process = SimpleNamespace(stop=failed_stop, release=lambda: released.append(True),
                                    stdin=streams[0], stdout=streams[1], stderr=streams[2])
    runner._closed = threading.Event()
    runner._writes = queue.Queue(maxsize=1)
    runner._threads = []
    with pytest.raises(OSError, match='termination API'):
        runner.close()
    assert released == [True]
    assert runner.process is None
    assert all(stream.closed for stream in streams)


def test_windows_runner_does_not_inherit_other_open_host_handles(tmp_path):
    import msvcrt
    secret = tmp_path / 'inheritable.txt'
    secret.write_bytes(b'host-handle-canary')
    definition = node('''def run(payload, state, params):
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32')
    kernel.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                               ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    buffer = ctypes.create_string_buffer(18)
    count = wintypes.DWORD()
    try:
        ok = kernel.ReadFile(payload['handle'], buffer, len(buffer), ctypes.byref(count), None)
    except OSError:
        ok = False
    return {'outputs': {'read': bool(ok) and buffer.raw[:count.value] == b'host-handle-canary'},
            'state': {}, 'events': [], 'metrics': {}}
''')
    with secret.open('rb') as stream:
        os.set_inheritable(stream.fileno(), True)
        try:
            with CustomRunner() as runner:
                result = runner.run(definition, {'handle': msvcrt.get_osfhandle(stream.fileno())}, {}, {})
        finally:
            os.set_inheritable(stream.fileno(), False)
    assert result['outputs']['read'] is False


@pytest.mark.parametrize('descriptor', [1, 2])
def test_windows_runner_bounds_raw_output_and_cleans_threads(descriptor):
    definition = node('''def run(payload, state, params):
    import os
    while True:
        os.write(payload['descriptor'], b'x' * 65536)
''')
    with CustomRunner() as runner:
        process = runner.process
        with pytest.raises(ValueError, match='大小上限|timeout|逾時'):
            runner.run(definition, {'descriptor': descriptor}, {}, {})
        assert process.poll() is not None


def test_windows_workers_cannot_open_sibling_process_or_thread_for_mutation():
    definition = node('''def run(payload, state, params):
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32')
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenThread.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    result = {}
    for name, access in [('read_memory', 0x10), ('write_memory', 0x28), ('terminate', 1),
                         ('duplicate_handles', 0x40), ('change_acl', 0x40000)]:
        handle = kernel.OpenProcess(access, False, payload['pid'])
        result[name] = bool(handle)
        if handle:
            kernel.CloseHandle(handle)
    for name, access in [('thread_context', 0x18), ('thread_suspend', 2), ('thread_terminate', 1)]:
        handle = kernel.OpenThread(access, False, payload['tid'])
        result[name] = bool(handle)
        if handle:
            kernel.CloseHandle(handle)
    return {'outputs': result, 'state': {}, 'events': [], 'metrics': {}}
''')
    with CustomRunner() as victim, CustomRunner() as attacker:
        result = attacker.run(definition, {'pid': victim.process.pid, 'tid': victim.process.tid}, {}, {})
        assert result['outputs'] == {name: False for name in (
            'read_memory', 'write_memory', 'terminate', 'duplicate_handles', 'change_acl',
            'thread_context', 'thread_suspend', 'thread_terminate')}
        assert victim.process.poll() is None


def test_windows_runner_rejects_background_threads_before_returning_state():
    definition = node('''def run(payload, state, params):
    import threading, time
    threading.Thread(target=time.sleep, args=(5,), daemon=True).start()
    return {'outputs': {}, 'state': {'value': 999}, 'events': [], 'metrics': {}}
''')
    with CustomRunner() as runner:
        process = runner.process
        with pytest.raises(ValueError, match='thread|執行緒'):
            runner.run(definition, {}, {'value': 1}, {})
        assert process.poll() is not None
