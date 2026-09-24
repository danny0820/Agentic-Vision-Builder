"""Local production service control for Windows and POSIX systems."""
import argparse
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid

import psutil

if os.name == 'nt':
    import msvcrt
else:
    import fcntl

try:
    from .launch import PROJECT, alive, frontend_url, load_environment
except ImportError:
    from launch import PROJECT, alive, frontend_url, load_environment


def living(process):
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def identity(process):
    return {'pid': process.pid, 'created': process.create_time(), 'executable': process.exe()}


class Service:
    def __init__(self, project=PROJECT):
        self.project = Path(project).resolve()
        self.control = self.project / 'data'
        self.control.mkdir(exist_ok=True)
        self.pid_file = self.control / 'inspectflow.pid'
        self.record = self.control / 'inspectflow-service.json'
        self.log = self.control / 'logs/inspectflow.log'
        self.env = load_environment(self.project)
        self.url = self.env.get('INSPECTFLOW_PUBLIC_URL', frontend_url(
            self.env.get('INSPECTFLOW_HOST', '127.0.0.1'))).rstrip('/')

    @contextmanager
    def lock(self):
        with (self.control / 'service.lock').open('a+b') as handle:
            # Windows locks a byte range, including when the file is first created.
            if os.name == 'nt':
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b'\0')
                    handle.flush()
                handle.seek(0)
            try:
                if os.name == 'nt':
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError('另一個部署／啟停操作正在執行，請稍後再試。') from exc
            try:
                yield
            finally:
                if os.name == 'nt':
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_UN)

    def _record(self):
        try:
            return json.loads(self.record.read_text())
        except (FileNotFoundError, ValueError):
            return {}

    def _resolve(self, saved):
        try:
            process = psutil.Process(saved['pid'])
            if (living(process) and process.create_time() == saved['created']
                    and process.exe() == saved['executable']
                    and Path(process.cwd()).resolve() == self.project):
                return process
        except (psutil.NoSuchProcess, psutil.AccessDenied, KeyError, TypeError):
            pass
        return None

    def _is_launcher(self, process):
        try:
            if not living(process) or Path(process.cwd()).resolve() != self.project:
                return False
            args = process.cmdline()
            return ('--production' in args and Path(process.exe()).resolve() == Path(sys.executable).resolve()
                    and any((self.project / arg).resolve() == self.project / 'scripts/launch.py'
                            for arg in args[1:] if Path(arg).name == 'launch.py'))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False

    def launcher(self):
        # Discovery also adopts old manually launched services and missing/stale PID files.
        matches = [p for p in psutil.process_iter() if self._is_launcher(p)]
        if len(matches) > 1:
            raise RuntimeError('找到多個本專案正式啟動器，請先檢查程序，未自動終止。')
        return matches[0] if matches else None

    def _children(self):
        return [process for saved in self._record().get('children', [])
                if (process := self._resolve(saved)) is not None]

    def _write_record(self, record):
        temporary = self.record.with_suffix('.tmp')
        temporary.write_text(json.dumps(record))
        temporary.replace(self.record)

    def _save(self, process):
        try:
            children = [identity(p) for p in process.children(recursive=True) if living(p)]
            record = {'launcher': identity(process), 'children': children,
                      'data_root': str(self._runtime_data(process))}
        except psutil.NoSuchProcess:
            return
        self._write_record(record)
        self.pid_file.write_text(str(process.pid) + '\n')

    def status(self):
        process = self.launcher()
        return {'running': process is not None, 'pid': process.pid if process else None,
                'healthy': bool(process and alive(f'{self.url}/api/health', True) and alive(f'{self.url}/')),
                'url': self.url + '/', 'log': str(self.log),
                'remaining_children': len(self._children()) if process is None else 0}

    def logs(self):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.log.touch(exist_ok=True)
        position = 0
        previous = None
        while True:
            try:
                # Reopen between reads so log rotation also works on Windows.
                with self.log.open(encoding='utf-8', errors='replace') as handle:
                    stat = os.fstat(handle.fileno())
                    current = (stat.st_dev, stat.st_ino)
                    if previous is None:
                        output = ''.join(deque(handle, maxlen=80))
                    else:
                        if previous == current and stat.st_size >= position:
                            handle.seek(position)
                        output = handle.read()
                    position = handle.tell()
                    previous = current
                if output:
                    print(output, end='', flush=True)
            except FileNotFoundError:
                pass
            time.sleep(.25)

    def _runtime_data(self, process):
        # A legacy launcher loads .env for its children, not its own OS environment.
        candidates = [p for p in process.children(recursive=True)
                      if 'backend.main:app' in p.cmdline()]
        env = (candidates[0] if candidates else process).environ()
        return (self.project / env.get('INSPECTFLOW_DATA', 'data')).resolve()

    def _check_jobs(self, force, process):
        if force:
            return
        root = self._runtime_data(process) if process else Path(self._record().get(
            'data_root', self.project / self.env.get('INSPECTFLOW_DATA', 'data')))
        database = root / 'inspectflow.sqlite'
        if database.exists():
            with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as connection:
                busy = sum(json.loads(row[0]).get('status') in ('queued', 'running')
                           for row in connection.execute('SELECT body FROM jobs'))
                if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='realtime_sessions'").fetchone():
                    busy += sum(json.loads(row[0]).get('status') in ('starting', 'running', 'stopping')
                                for row in connection.execute('SELECT body FROM realtime_sessions'))
            if busy:
                raise RuntimeError(f'有 {busy} 個工作執行中／排隊中；若確定要中斷，請加 --force。')

    def start(self, timeout=120):
        existing = self.launcher()
        if existing:
            self._save(existing)
            if not self.status()['healthy']:
                raise RuntimeError('服務程序已存在但未就緒，請查看日誌或使用 restart。')
            print(f'已在執行（PID {existing.pid}）：{self.url}/', flush=True)
            return existing.pid
        if self._children():
            raise RuntimeError('上次啟動仍有殘留子程序，請先執行 stop。')
        self.log.parent.mkdir(parents=True, exist_ok=True)
        ready = self.control / f'service-ready-{uuid.uuid4().hex}.json'
        with self.log.open('ab', buffering=0) as log:
            child = subprocess.Popen(
                [sys.executable, 'scripts/launch.py', '--production', '--no-browser'],
                cwd=self.project, env={**self.env, 'PYTHONUNBUFFERED': '1',
                                       'PYTHONIOENCODING': 'utf-8',
                                       'INSPECTFLOW_READY_FILE': str(ready)},
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=os.name != 'nt',
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        process = psutil.Process(child.pid)
        try:
            deadline = time.monotonic() + timeout
            while child.poll() is None and time.monotonic() < deadline:
                self._save(process)
                try:
                    ready_pid = json.loads(ready.read_text()).get('pid')
                    # Windows virtual environments use a redirector process. The
                    # Python worker that acknowledges readiness is its child.
                    owned = [process, *process.children(recursive=True)]
                    acknowledged = any(p.pid == ready_pid and living(p) for p in owned)
                except (FileNotFoundError, ValueError, psutil.NoSuchProcess):
                    acknowledged = False
                if (acknowledged and alive(f'{self.url}/api/health', True)
                        and alive(f'{self.url}/') and child.poll() is None):
                    self._save(process)
                    print(f'已啟動（PID {child.pid}）：{self.url}/\n日誌：{self.log}', flush=True)
                    return child.pid
                time.sleep(.25)
            raise RuntimeError(f'啟動失敗或逾時，請查看 {self.log}')
        except BaseException:
            self.stop(force=True)
            child.wait(timeout=5)
            raise
        finally:
            ready.unlink(missing_ok=True)

    def stop(self, force=False):
        process = self.launcher()
        tracked = self._children()
        if process or tracked:
            self._check_jobs(force, process)
        if process:
            self._save(process)
        # A crashed launcher can leave captured children that have spawned newer
        # workers. Discover those descendants before terminating their parents.
        roots = [*tracked, *([process] if process else [])]
        for parent in roots:
            try:
                tracked.extend(parent.children(recursive=True))
            except psutil.NoSuchProcess:
                pass
        tracked = list({p.pid: p for p in tracked}.values())
        if tracked:
            saved = self._record()
            identities = []
            for child in tracked:
                try:
                    identities.append(identity(child))
                except psutil.NoSuchProcess:
                    pass
            saved['children'] = identities
            self._write_record(saved)
        if process:
            process.terminate()
            deadline = time.monotonic() + 30
            while living(process) and time.monotonic() < deadline:
                time.sleep(.1)
            if living(process):
                process.kill()
        # Only touch captured children, whose psutil identities protect against PID reuse.
        for child in tracked:
            if living(child):
                child.terminate()
        deadline = time.monotonic() + 5
        while any(living(p) for p in tracked) and time.monotonic() < deadline:
            time.sleep(.1)
        for child in tracked:
            if living(child):
                child.kill()
        remaining = [*tracked, *([process] if process else [])]
        deadline = time.monotonic() + 5
        while any(living(p) for p in remaining) and time.monotonic() < deadline:
            time.sleep(.1)
        if any(living(p) for p in remaining):
            raise RuntimeError('部分服務程序尚未結束，保留程序紀錄供下一次停止使用。')
        self.pid_file.unlink(missing_ok=True)
        self.record.unlink(missing_ok=True)
        print('Agentic Vision Builder 已停止。', flush=True)

    def deploy(self, force=False, install_deps=False):
        self.stop(force=force)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        output = self.project / 'dist'
        backup = self.control / 'deployment-backups' / f'dist-{stamp}'
        if output.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            output.rename(backup)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        build_log = self.log.parent / f'deploy-{stamp}.log'
        commands = []
        if install_deps:
            commands.extend([[sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt',
                              '-r', 'requirements-deploy.txt'], ['npm', 'ci']])
        commands.extend([['npx', 'tsc', '--noEmit'], ['npm', 'run', 'lint'], ['npm', 'run', 'build:local']])
        try:
            with build_log.open('w') as log:
                for command in commands:
                    print('執行：' + ' '.join(command), flush=True)
                    executable = shutil.which(command[0], path=self.env.get('PATH'))
                    if not executable:
                        raise FileNotFoundError(f'找不到執行檔：{command[0]}')
                    # All child output stays inspectable without loading it into memory.
                    subprocess.run([executable, *command[1:]], cwd=self.project,
                                   env=self.env, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                                   check=True)
        except BaseException:
            if output.exists():
                shutil.rmtree(output)
            if backup.exists():
                backup.rename(output)
            print(f'部署失敗：已恢復原前端建置，服務保持停止。日誌：{build_log}', file=sys.stderr)
            raise
        print(f'建置成功。部署日誌：{build_log}', flush=True)
        if backup.exists():
            print(f'上一份前端建置：{backup}', flush=True)
        return self.start()


def main():
    parser = argparse.ArgumentParser(description='Agentic Vision Builder 部署與服務管理')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('start', 'stop', 'restart', 'deploy', 'status', 'logs'):
        command = sub.add_parser(name)
        if name in ('stop', 'restart', 'deploy'):
            command.add_argument('--force', action='store_true', help='中斷執行中工作')
        if name == 'deploy':
            command.add_argument('--install-deps', action='store_true', help='更新基礎 Python 與 npm 依賴；不變動模型依賴')
    args = parser.parse_args()
    managed = Service()
    try:
        if args.command == 'logs':
            managed.logs()
            return 0
        with managed.lock():
            if args.command == 'status':
                state = managed.status()
                print(json.dumps(state, ensure_ascii=False, indent=2))
                return 0 if state['healthy'] else 1
            if args.command == 'start':
                managed.start()
            elif args.command == 'stop':
                managed.stop(force=args.force)
            elif args.command == 'restart':
                managed.stop(force=args.force)
                managed.start()
            elif args.command == 'deploy':
                managed.deploy(force=args.force, install_deps=args.install_deps)
    except (RuntimeError, OSError, subprocess.SubprocessError, sqlite3.Error, psutil.Error) as exc:
        print(f'錯誤：{exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('操作已中斷。', file=sys.stderr)
        return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
