"""Bounded ownership-aware cleanup for optional supervised training children.

psutil ships with the Ultralytics dependency and is imported only when needed.
Persisted PIDs are never trusted alone: creation time, executable and the unique
job request path identify the worker. terminate/kill also use psutil's PID-reuse
checks. Normal workers watch their parent and can terminate only themselves.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


class WorkerCleanupError(RuntimeError):
    """Keep the heavy-work slot occupied until the remaining worker is stopped."""


def _psutil():
    try:
        import psutil
    except ImportError as exc:
        raise ValueError('請安裝 requirements-supervised.txt，以安全管理訓練子程序。') from exc
    return psutil


def capture_identity(pid: int) -> dict:
    process = _psutil().Process(pid)
    return {'pid': process.pid, 'created': process.create_time(),
            'executable': str(Path(process.exe()).resolve())}


def _same_path(left, right) -> bool:
    return os.path.normcase(str(Path(left).resolve())) == os.path.normcase(str(Path(right).resolve()))


def _matching_process(identity: dict):
    psutil = _psutil()
    try:
        process = psutil.Process(int(identity['pid']))
        if (process.create_time() != identity['created']
                or not _same_path(process.exe(), identity['executable'])
                or not process.is_running() or process.status() == psutil.STATUS_ZOMBIE):
            return None
        return process
    except (psutil.NoSuchProcess, KeyError, TypeError, ValueError):
        return None


def identity_alive(identity: dict) -> bool:
    return _matching_process(identity) is not None


def _is_job_worker(process, request_path: Path) -> bool:
    """Match the exact module and request argument; never kill a generic Python PID."""
    psutil = _psutil()
    try:
        arguments = process.cmdline()
        index = arguments.index('--request')
        module = arguments.index('-m')
        return (module + 1 < len(arguments) and arguments[module + 1] == 'backend.training_worker'
                and index + 1 < len(arguments) and _same_path(arguments[index + 1], request_path))
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError, IndexError):
        return False


def _stop_identity(identity: dict, request_path: Path) -> None:
    psutil = _psutil()
    process = _matching_process(identity)
    if process is None:
        return  # The worker exited or this PID belongs to a later, unrelated process.
    if not _is_job_worker(process, request_path):
        raise WorkerCleanupError('訓練 PID 的身分與工作不符；未終止任何其他程序，請檢查工作紀錄。')
    try:
        try:
            process.wait(timeout=.5)  # Let the worker observe its cancellation marker.
            return
        except psutil.TimeoutExpired:
            # A restarted API cannot reap another parent's POSIX zombie.
            # It has already stopped executing, even if wait() times out.
            if not identity_alive(identity):
                return
            process.terminate()
        try:
            process.wait(timeout=2)
        except psutil.TimeoutExpired:
            if not identity_alive(identity):
                return
            process.kill()
            process.wait(timeout=2)
    except psutil.NoSuchProcess:
        return
    except (psutil.AccessDenied, psutil.TimeoutExpired) as exc:
        if isinstance(exc, psutil.TimeoutExpired) and not identity_alive(identity):
            return
        raise WorkerCleanupError('無法在期限內結束上次訓練子程序；為避免重疊，暫不啟動新工作。') from exc


def recover_worker(directory: Path, job: dict) -> None:
    """Before reopening a heavy-work slot, stop every verified orphan for this job."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'cancel').touch()
    if job.get('kind') != 'training' or job.get('method') not in ('classifier', 'detector'):
        return
    request_path = directory / 'request.json'
    identities = []
    if job.get('worker_identity'):
        identities.append(job['worker_identity'])
    identity_path = directory / 'worker_identity.json'
    if identity_path.is_file():
        try:
            identities.append(json.loads(identity_path.read_text(encoding='utf-8')))
        except (OSError, ValueError):
            pass  # The exact command-line scan below covers interrupted writes.
    if not request_path.is_file() and not identities and not job.get('worker_pid'):
        return  # Queued/preparing job: no subprocess could have been spawned yet.
    psutil = _psutil()
    # Covers the tiny Popen -> saved PID window, and older jobs with no birth time.
    for process in psutil.process_iter(['pid']):
        if _is_job_worker(process, request_path):
            try:
                identities.append(capture_identity(process.pid))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    seen = set()
    for identity in identities:
        key = (identity.get('pid'), identity.get('created'))
        if key not in seen:
            _stop_identity(identity, request_path)
            seen.add(key)


def terminate_popen(process: subprocess.Popen, timeout: float = 2) -> None:
    """Always reap this invocation's child; bounded escalation also works on POSIX."""
    if process.poll() is not None:
        process.wait(timeout=timeout)
        return
    try:
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=timeout)
    except ProcessLookupError:
        process.wait(timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise WorkerCleanupError('訓練子程序未能結束；此工作仍占用執行名額，請重新啟動以回收程序。') from exc


def monitor_worker(request: dict):
    """Watch API parent death and stuck cancellation; hard-stop only this worker.

    Returns a callback used in worker.main()'s finally block. Direct algorithm
    tests invoking run_training() do not start a process-lifecycle monitor.
    """
    if not request.get('parent_identity') and not request.get('worker_identity_path'):
        return lambda: None  # Standalone CLI requests have no API-owned lifecycle.
    identity_path = request.get('worker_identity_path')
    if identity_path:
        path = Path(identity_path)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(capture_identity(os.getpid())), encoding='utf-8')
        temporary.replace(path)
    parent = request.get('parent_identity')
    cancel_path = Path(request['cancel_path'])
    stopped = threading.Event()

    def watch():
        deadline = None
        while not stopped.wait(.2):
            now = time.monotonic()
            if cancel_path.exists():
                deadline = min(deadline or now + 10, now + 10)
            if parent:
                try:
                    parent_alive = identity_alive(parent)
                except Exception:
                    parent_alive = False  # A child cannot run unattended if ownership is unknown.
                if not parent_alive:
                    try:
                        cancel_path.touch()
                    except OSError:
                        pass  # Missing job storage cannot disable our self-termination.
                    deadline = min(deadline or now + 1, now + 1)
            if deadline is not None and now >= deadline:
                os._exit(2)  # Only ourselves; no PID reuse or unrelated process risk.

    thread = threading.Thread(target=watch, name='training-parent-monitor', daemon=True)
    thread.start()

    def stop():
        stopped.set()
        thread.join(timeout=1)

    return stop
