"""Real Windows file-I/O and sandbox regressions; uses a new isolated run directory.

Activate Python 3.12, then run ``python scripts/verify_windows_runtime.py``.
Use --data-root to also check a directory watched by a running local dev server.
The training checks exercise worker orchestration with a tiny checkpoint fixture,
not model training or industrial prediction accuracy. Evidence is kept on disk.
"""

import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import traceback
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def definition(code):
    return {'id': 'windows-verification', 'name': 'Windows verification',
            'version': 1, 'code': code,
            'code_hash': hashlib.sha256(code.encode()).hexdigest(),
            'input_schema': {}, 'output_schema': {}, 'params_schema': {}}


def main():
    if os.name != 'nt':
        raise SystemExit('This regression check requires Windows and Python 3.12.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data' / 'fixes-windows')
    args = parser.parse_args()
    args.data_root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='verify-', dir=args.data_root.resolve()))
    os.environ['INSPECTFLOW_DATA'] = str(run / 'runtime')
    from backend import runtime_io, training_worker, windows_custom_runner as windows
    from backend.custom_runner import CustomRunner

    checks = []

    def check(name, action):
        try:
            detail = action()
            checks.append({'name': name, 'status': 'pass', 'detail': detail})
        except Exception as exc:
            checks.append({'name': name, 'status': 'fail', 'error': str(exc),
                           'traceback': traceback.format_exc()})
        print(name + ': ' + checks[-1]['status'], flush=True)

    def locked_cold_start():
        # Reproduce a watcher holding a child directory without delete sharing.
        # Actual Win32 handles stay open throughout real LPAC initialization.
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD,
            wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
            wintypes.HANDLE]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        original_acl = windows._runtime_acl
        handles = []

        def acl(stage, *acl_args, **kwargs):
            original_acl(stage, *acl_args, **kwargs)
            if kwargs.get('fresh'):
                handle = kernel.CreateFileW(str(stage / 'Lib'), 0x80000000,
                                            3, None, 3, 0x02000000, None)
                if handle == ctypes.c_void_p(-1).value:
                    raise ctypes.WinError(ctypes.get_last_error())
                handles.append(handle)

        try:
            with patch.object(windows, '_runtime_acl', acl):
                with CustomRunner() as runner:
                    result = runner.run(definition(
                        "def run(payload,state,params):\n"
                        "    return {'outputs': {'ok': True}, 'state': {}, "
                        "'events': [], 'metrics': {}}"), {}, {}, {})
                    assert result['outputs'] == {'ok': True}
            assert handles, 'The check must build a fresh runtime.'
            return {'ready': True, 'open_child_handles': len(handles)}
        finally:
            for handle in handles:
                kernel.CloseHandle(handle)

    check('cold_start_with_locked_child_directory', locked_cold_start)

    def warm_security():
        canary = run / 'private-canary.txt'
        canary.write_text('PRIVATE_WINDOWS_VERIFICATION', encoding='utf-8')
        code = ("import sys\ndef run(payload,state,params):\n"
                "    denied = {}\n"
                "    for key, path in [('private', params['path']), "
                "('runtime_write', sys.executable)]:\n"
                "        try:\n"
                "            with open(path, 'rb' if key == 'private' else 'ab') as f:\n"
                "                denied[key] = False\n"
                "        except PermissionError:\n"
                "            denied[key] = True\n"
                "    return {'outputs': denied, 'state': {}, 'events': [], 'metrics': {}}")
        with CustomRunner() as runner:
            result = runner.run(definition(code), {}, {}, {'path': str(canary)})
        assert result['outputs'] == {'private': True, 'runtime_write': True}, result
        return result['outputs']

    check('warm_start_private_read_and_runtime_write_denied', warm_security)

    def cache_integrity():
        cache = run / 'runtime' / 'custom-python'
        stages = [path for path in cache.glob('windows-*') if (path / '.ready').is_file()]
        assert len(stages) == 1, 'Warm startup should reuse the verified cache.'
        stage = stages[0]
        worker = stage / 'custom_worker.py'
        original = worker.read_bytes()
        try:
            worker.write_bytes(original + b'\n# unexpected runtime mutation\n')
            try:
                with CustomRunner():
                    pass
            except ValueError as exc:
                assert 'custom_worker.py' in str(exc), str(exc)
            else:
                raise AssertionError('A changed cached runtime must not launch.')
        finally:
            worker.write_bytes(original)
        # A failed/interrupted builder has no ready marker and is never used.
        incomplete = stage.with_name(stage.name.rsplit('-', 1)[0] + '-incomplete')
        incomplete.mkdir()
        (incomplete / 'custom_worker.py').write_text('raise RuntimeError("unverified")')
        with CustomRunner():
            pass
        assert not (incomplete / '.ready').exists()
        return {'cache_reused': True, 'tampered_code_rejected': True,
                'unpublished_directory_ignored': True}

    check('cache_integrity_and_publication', cache_integrity)

    def retry_progress():
        path = run / 'retry-progress.json'
        training_worker.atomic_json(path, {'epoch': 18})
        reader = path.open('r', encoding='utf-8')
        release = threading.Timer(.05, reader.close)
        release.start()
        try:
            training_worker.atomic_json(path, {'epoch': 19})
        finally:
            release.join()
            reader.close()
        assert json.loads(path.read_text(encoding='utf-8')) == {'epoch': 19}
        return {'epoch': 19}

    check('atomic_json_recovers_after_transient_reader', retry_progress)

    def retry_replacefile_cannot_remove_replaced():
        path = run / 'replacefile-1175.json'
        runtime_io.atomic_json(path, {'epoch': 18})
        original = runtime_io._replace
        attempts = 0

        def fail_once(source, target):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ctypes.WinError(1175)
            return original(source, target)

        with patch.object(runtime_io, '_replace', side_effect=fail_once):
            runtime_io.atomic_json(path, {'epoch': 19})
        assert json.loads(path.read_text(encoding='utf-8')) == {'epoch': 19}
        assert attempts == 2, attempts
        return {'epoch': 19, 'attempts': attempts}

    check('atomic_json_retries_replacefile_1175', retry_replacefile_cannot_remove_replaced)

    def shared_reader():
        from backend.runtime_io import atomic_json, read_json
        path = run / 'shared-progress.json'
        atomic_json(path, {'epoch': 18})
        original_load = json.load

        def replace_during_read(stream):
            value = original_load(stream)
            atomic_json(path, {'epoch': 19})
            return value

        with patch('backend.runtime_io.json.load', replace_during_read):
            assert read_json(path) == {'epoch': 18}
        assert read_json(path) == {'epoch': 19}
        return {'old_snapshot': 18, 'new_snapshot': 19}

    check('progress_reader_allows_atomic_replacement', shared_reader)

    def training_fixture(output, progress_path):
        output.mkdir(exist_ok=True)
        request = {'output_dir': str(output), 'progress_path': str(progress_path)}

        def train(config, dataset, target, native, cancelled, progress):
            checkpoint = target / 'selected.pt'
            checkpoint.write_bytes(b'CHECKPOINT_ORCHESTRATION_FIXTURE_NOT_A_MODEL')
            for epoch in range(1, 4):
                progress('training', epoch, {'accuracy': 1.0})
            return {'status': 'completed', 'completed_epochs': 3,
                    'metrics': {'accuracy': 1.0}, 'checkpoint_path': str(checkpoint)}

        integration = SimpleNamespace(read_checkpoint=lambda _: {}, train=train)
        with patch.object(training_worker, 'validate_request',
                          return_value=('classifier', {'model_path': 'fixture', 'epochs': 3}, {})), \
                patch.dict(sys.modules, {'backend.efficientnet': integration}):
            return training_worker.run_training(request)

    def locked_training_progress():
        progress = run / 'held-progress.json'
        training_worker.atomic_json(progress, {'stage': 'queued'})
        with progress.open('r', encoding='utf-8'):
            result = training_fixture(run / 'completed-training', progress)
        assert result['status'] == 'completed', result
        durable = json.loads((run / 'completed-training' / 'result.json').read_text(encoding='utf-8'))
        assert durable['status'] == 'completed'
        assert Path(durable['checkpoint_path']).is_file()
        return {'status': durable['status'], 'completed_epochs': durable['completed_epochs'],
                'scope': 'Real worker orchestration and file I/O; checkpoint fixture only.'}

    check('locked_progress_does_not_fail_completed_training', locked_training_progress)

    def locked_result_fails():
        output = run / 'blocked-result'
        output.mkdir()
        path = output / 'result.json'
        training_worker.atomic_json(path, {'status': 'old-result'})
        with path.open('r', encoding='utf-8'):
            try:
                training_fixture(output, output / 'progress.json')
            except PermissionError:
                pass
            else:
                raise AssertionError('Durable result failure must escape the worker.')
        assert json.loads(path.read_text(encoding='utf-8')) == {'status': 'old-result'}
        assert not list(output.glob('*.tmp'))
        return {'durable_failure_propagated': True}

    check('durable_result_write_failure_remains_fatal', locked_result_fails)
    evidence = {'directory': str(run), 'checks': checks,
                'passed': sum(item['status'] == 'pass' for item in checks),
                'failed': sum(item['status'] == 'fail' for item in checks)}
    target = run / 'evidence.json'
    target.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
    print(str(target), flush=True)
    return 1 if evidence['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
