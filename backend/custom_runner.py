"""Bounded custom-node calls in a persistent, fail-closed bubblewrap sandbox."""

import copy
import json
import math
import os
from pathlib import Path
import selectors
import select
import shutil
import signal
import subprocess
import threading
import time


# The bundled counters retain up to 4096 opaque identities. The previous 64 KiB
# state cap failed well before that advertised bound. Keep a separate 4 MiB
# transport budget for state, frame payload and source code together.
MAX_MESSAGE = 4 * 1024 * 1024
MAX_STATE = 1024 * 1024


def json_value(value, name='value', limit=MAX_MESSAGE):
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f'{name} 必須是有限大小的 JSON: {exc}') from exc
    if len(encoded.encode()) > limit:
        raise ValueError(f'{name} 超過大小上限 {limit} bytes')
    return json.loads(encoded)


def validate_schema(schema, depth=0):
    if not isinstance(schema, dict) or depth > 8:
        raise ValueError('Schema 必須是物件，巢狀最多 8 層')
    supported = {'type', 'properties', 'required', 'additionalProperties', 'items',
                 'enum', 'default', 'title', 'description', 'minimum', 'maximum',
                 'minItems', 'maxItems', 'minLength', 'maxLength', 'format'}
    unknown = set(schema) - supported
    if unknown:
        raise ValueError('不支援的 schema 欄位: ' + ', '.join(sorted(unknown)))
    if schema.get('type') not in (None, 'object', 'array', 'string', 'number',
                                  'integer', 'boolean', 'null', 'line'):
        raise ValueError('不支援的 schema type')
    properties = schema.get('properties', {})
    if not isinstance(properties, dict) or len(properties) > 128:
        raise ValueError('Schema properties 必須為物件且最多 128 欄')
    for child in properties.values():
        validate_schema(child, depth + 1)
    if 'items' in schema:
        validate_schema(schema['items'], depth + 1)
    required = schema.get('required', [])
    if not isinstance(required, list) or any(not isinstance(item, str) for item in required):
        raise ValueError('Schema required 必須是字串清單')
    if 'enum' in schema and (not isinstance(schema['enum'], list) or not schema['enum']):
        raise ValueError('Schema enum 必須是非空清單')
    for key in ('minimum', 'maximum', 'minItems', 'maxItems', 'minLength', 'maxLength'):
        if key in schema and (not isinstance(schema[key], (int, float)) or isinstance(schema[key], bool)):
            raise ValueError(f'Schema {key} 必須是數字')
    if 'additionalProperties' in schema and not isinstance(schema['additionalProperties'], bool):
        raise ValueError('additionalProperties 目前支援 true / false')
    return schema


def check_schema(value, schema, path='value', pixel_lines=False):
    kind = schema.get('type')
    types = {'object': dict, 'array': list, 'string': str, 'boolean': bool,
             'number': (int, float), 'integer': int, 'null': type(None), 'line': dict}
    if kind and (not isinstance(value, types[kind]) or
                 kind in ('number', 'integer') and isinstance(value, bool)):
        raise ValueError(f'{path} 必須是 {kind}')
    if 'enum' in schema and value not in schema['enum']:
        raise ValueError(f'{path} 不在 enum 中')
    if isinstance(value, dict):
        for key in schema.get('required', []):
            if key not in value:
                raise ValueError(f'{path}.{key} 為必要欄位')
        props = schema.get('properties', {})
        extra = set(value) - set(props)
        if schema.get('additionalProperties') is False and extra:
            raise ValueError(f'{path} 含未宣告欄位：{", ".join(sorted(extra))}'
                             f'（可用：{", ".join(props) or "無"}）')
        for key, child in props.items():
            if key in value:
                if pixel_lines and key in ('x1', 'y1', 'x2', 'y2') and (
                        kind == 'line' or schema.get('format') == 'line'):
                    # Bounds/enum describe saved normalized configuration. The
                    # executor already checked these before converting pixels.
                    child = {key: item for key, item in child.items()
                             if key not in ('minimum', 'maximum', 'enum')}
                    child['type'] = 'number'
                check_schema(value[key], child, f'{path}.{key}', pixel_lines=pixel_lines)
        if kind == 'line' or schema.get('format') == 'line':
            for key in ('x1', 'y1', 'x2', 'y2'):
                coordinate = value.get(key)
                if not isinstance(coordinate, (float, int)) or isinstance(coordinate, bool) or not math.isfinite(coordinate):
                    raise ValueError(f'{path}.{key} 必須是有限座標')
            if value['x1'] == value['x2'] and value['y1'] == value['y2']:
                raise ValueError(f'{path} 的線段不能為零長度')
    if isinstance(value, list):
        for item in value:
            check_schema(item, schema.get('items', {}), path + '[]', pixel_lines=pixel_lines)
        for key, comparison in (('minItems', len(value) < schema.get('minItems', 0)),
                                ('maxItems', len(value) > schema.get('maxItems', MAX_MESSAGE))):
            if comparison:
                raise ValueError(f'{path} 不符合 {key}')
    if isinstance(value, str) and not schema.get('minLength', 0) <= len(value) <= schema.get('maxLength', MAX_MESSAGE):
        raise ValueError(f'{path} 字串長度超出範圍')
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value < schema.get('minimum', -math.inf) or value > schema.get('maximum', math.inf):
            raise ValueError(f'{path} 數值超出範圍')


def params_with_defaults(params, schema, *, pixel_lines=False):
    if not isinstance(params, dict):
        raise ValueError('params 必須是 JSON object')
    result = copy.deepcopy(params)
    for key, child in schema.get('properties', {}).items():
        if key not in result and 'default' in child:
            result[key] = copy.deepcopy(child['default'])
    check_schema(result, schema, 'params', pixel_lines=pixel_lines)
    return result


def pixel_params(params, schema, frame):
    """Resolve editor defaults/normalized lines identically in tests and live frames."""
    result = params_with_defaults(params, schema)
    for key, child in schema.get('properties', {}).items():
        if key not in result or child.get('type') != 'line' and child.get('format') != 'line':
            continue
        if not isinstance(frame, dict):
            raise ValueError('line 參數需要 payload.frame 物件')
        width, height = frame.get('width'), frame.get('height')
        if any(not isinstance(value, (int, float)) or isinstance(value, bool) or
               not math.isfinite(value) or value <= 0 for value in (width, height)):
            raise ValueError('line 參數需要 payload.frame.width / height 正數尺寸')
        line = result[key]
        if any(not 0 <= line[axis] <= 1 for axis in ('x1', 'y1', 'x2', 'y2')):
            raise ValueError(f'params.{key} 必須是 0 到 1 的正規化座標')
        result[key] = {**line, 'x1': line['x1'] * width, 'x2': line['x2'] * width,
                       'y1': line['y1'] * height, 'y2': line['y2'] * height}
    return result


def validate_run_result(value, output_schema=None):
    value = json_value(value, 'result')
    if not isinstance(value, dict) or set(value) != {'outputs', 'state', 'events', 'metrics'}:
        raise ValueError('run 必須回傳 outputs、state、events、metrics 四個欄位')
    for key in ('outputs', 'state', 'metrics'):
        if not isinstance(value[key], dict):
            raise ValueError(f'{key} 必須是 JSON object')
    if not isinstance(value['events'], list) or len(value['events']) > 512 or any(
            not isinstance(item, dict) for item in value['events']):
        raise ValueError('events 必須是最多 512 個 JSON object 的陣列')
    json_value(value['state'], 'state', MAX_STATE)
    json_value(value['metrics'], 'metrics', MAX_STATE)
    check_schema(value['outputs'], output_schema or {}, 'outputs')
    return value


def _command():
    if os.getenv('INSPECTFLOW_CUSTOM_RUNNER', 'auto') not in ('auto', 'bwrap'):
        raise ValueError('自訂節點隔離執行已停用；Linux INSPECTFLOW_CUSTOM_RUNNER 必須為 auto 或 bwrap')
    executable = shutil.which('bwrap')
    python = Path(os.getenv('INSPECTFLOW_CUSTOM_PYTHON', '/usr/bin/python3.12')).resolve()
    stdlib = Path('/usr/lib') / python.name
    if not executable or not python.is_file() or not stdlib.is_dir():
        raise ValueError('隔離 runner 未就緒：需要 Linux bubblewrap、系統 Python 3.12 與 libseccomp2')
    command = [executable, '--unshare-all', '--new-session', '--die-with-parent',
               '--uid', '65534', '--gid', '65534', '--cap-drop', 'ALL', '--clearenv',
               '--ro-bind', str(python), '/usr/bin/python3.12',
               '--ro-bind', str(stdlib), '/usr/lib/python3.12']
    # Only runtime libraries are exposed; no project, datasets, home or /etc mounts.
    for directory in ('/lib/x86_64-linux-gnu', '/lib/aarch64-linux-gnu', '/lib64'):
        if Path(directory).exists():
            command.extend(['--ro-bind', directory, directory])
    command.extend(['--ro-bind', str(Path(__file__).with_name('custom_worker.py')), '/worker.py',
                    '--dir', '/tmp', '--dir', '/proc', '--dev', '/dev', '--chdir', '/tmp',
                    '--remount-ro', '/', '--setenv', 'PYTHONDONTWRITEBYTECODE', '1',
                    '/usr/bin/python3.12', '-I', '-S', '-u', '/worker.py'])
    return command


class CustomRunner:
    def __new__(cls, *args, **kwargs):
        if cls is CustomRunner and os.name == 'nt':
            from .windows_custom_runner import WindowsCustomRunner
            return object.__new__(WindowsCustomRunner)
        return object.__new__(cls)

    def __init__(self, timeout=2.0):
        self.timeout = min(max(float(timeout), 0.05), 10.0)
        self.process = None
        self._lock = threading.Lock()
        self._buffer = bytearray()
        self._stderr = bytearray()
        self._selector = selectors.DefaultSelector()
        try:
            self.process = subprocess.Popen(_command(), stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
                bufsize=0, env={'PATH': '/usr/bin:/bin'})
            self._selector.register(self.process.stdout, selectors.EVENT_READ, 'stdout')
            self._selector.register(self.process.stderr, selectors.EVENT_READ, 'stderr')
            os.set_blocking(self.process.stdin.fileno(), False)
            hello = self._read(5.0)
            if hello.get('ready') is not True or hello.get('uid') != 65534:
                raise ValueError('隔離 runner 未完成初始化')
        except Exception as exc:
            self.close()
            if isinstance(exc, ValueError):
                raise
            raise ValueError(f'隔離 runner 無法啟動: {exc}') from exc

    def _read(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            if b'\n' in self._buffer:
                line, _, remaining = self._buffer.partition(b'\n')
                self._buffer = bytearray(remaining)
                try:
                    value = json.loads(line)
                except (ValueError, UnicodeError) as exc:
                    raise ValueError('隔離 runner 回傳無效 JSON') from exc
                if not isinstance(value, dict):
                    raise ValueError('隔離 runner 回傳無效訊息')
                return value
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError(f'自訂節點執行逾時 (timeout {timeout:g}s)')
            for key, _ in self._selector.select(remaining):
                chunk = os.read(key.fileobj.fileno(), 65536)
                if not chunk:
                    self._selector.unregister(key.fileobj)
                    if key.data == 'stdout':
                        # stderr can become readable immediately after stdout EOF.
                        if self.process and self.process.stderr:
                            os.set_blocking(self.process.stderr.fileno(), False)
                            try:
                                self._stderr.extend(os.read(self.process.stderr.fileno(), 8192))
                            except BlockingIOError:
                                pass
                        detail = self._stderr.decode(errors='replace')[:2000]
                        raise ValueError('隔離 runner 已停止: ' + detail)
                    continue
                target = self._buffer if key.data == 'stdout' else self._stderr
                target.extend(chunk)
                if len(target) > (MAX_MESSAGE if key.data == 'stdout' else 16384):
                    raise ValueError('隔離 runner 輸出超過大小上限')

    def _write(self, encoded, deadline):
        view = memoryview(encoded)
        descriptor = self.process.stdin.fileno()
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError(f'自訂節點通訊逾時 (timeout {self.timeout:g}s)')
            _, writable, _ = select.select([], [descriptor], [], remaining)
            if writable:
                try:
                    written = os.write(descriptor, view[:65536])
                    view = view[written:]
                except BlockingIOError:
                    continue

    def run(self, definition, payload, state, params):
        from .custom_nodes import validate_definition
        definition = validate_definition(definition)
        if not isinstance(payload, dict) or not isinstance(state, dict) or not isinstance(params, dict):
            raise ValueError('payload、state、params 必須是 JSON object')
        state = json_value(state, 'state', MAX_STATE)
        params = params_with_defaults(params, definition['params_schema'], pixel_lines=True)
        check_schema(payload, definition.get('input_schema', {}), 'payload')
        request = json_value({'code': definition['code'], 'code_hash': definition['code_hash'],
                              'payload': payload, 'state': state, 'params': params}, 'request')
        encoded = (json.dumps(request, ensure_ascii=False, allow_nan=False) + '\n').encode()
        with self._lock:
            if self.process is None or self.process.poll() is not None:
                raise ValueError('隔離 runner 已關閉；請重新啟動檢測')
            try:
                deadline = time.monotonic() + self.timeout
                self._write(encoded, deadline)
                response = self._read(max(0.001, deadline - time.monotonic()))
                if not response.get('ok'):
                    location = f' (line {response["line"]})' if response.get('line') else ''
                    raise ValueError(str(response.get('error', '自訂節點錯誤')) + location)
                return validate_run_result(response.get('result'), definition['output_schema'])
            except Exception as exc:
                self.close()
                if isinstance(exc, ValueError):
                    raise
                raise ValueError(f'隔離 runner 通訊失敗: {exc}') from exc

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
        self._selector.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def runner_status():
    backend = 'windows-appcontainer' if os.name == 'nt' else 'bwrap'
    try:
        with CustomRunner():
            pass
        return {'ready': True, 'backend': backend,
                'detail': ('Windows LPAC / Job 隔離就緒；Python 標準函式庫，禁止網路、子程序與使用者資料存取'
                           if os.name == 'nt' else
                           'Linux namespace / seccomp 隔離就緒；Python 標準函式庫，無網路與主機資料存取')}
    except ValueError as exc:
        return {'ready': False, 'backend': backend, 'detail': str(exc)}
