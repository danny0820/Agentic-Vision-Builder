"""User-authored custom definitions, immutable versions and sequential tests."""

import ast
import copy
import hashlib
import json
import time
import uuid

from fastapi import HTTPException

from .custom_runner import (CustomRunner, MAX_STATE, json_value, runner_status,
                            validate_schema, pixel_params)


def validate_definition(value):
    value = json_value(value, 'definition', 4 * 1024 * 1024)
    if not isinstance(value, dict):
        raise ValueError('definition 必須是物件')
    source = value.get('code')
    if not isinstance(source, str) or not source.strip() or len(source.encode()) > 65536:
        raise ValueError('code 必須是非空 Python 原始碼，最多 64 KiB')
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f'Python 語法錯誤: {exc}') from exc
    run = next((item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == 'run'), None)
    if run is None or len(run.args.posonlyargs) + len(run.args.args) != 3 or run.args.vararg or run.args.kwarg or run.args.kwonlyargs:
        raise ValueError('必須定義 run(payload, state, params) 三參數函式')
    digest = hashlib.sha256(source.encode()).hexdigest()
    if value.get('code_hash') and value['code_hash'] != digest:
        raise ValueError('code_hash 雜湊不符；修改程式後請移除舊 hash 再建立新版本')
    name = value.get('name', '').strip() if isinstance(value.get('name'), str) else ''
    if not name or len(name) > 120:
        raise ValueError('節點名稱必填，最多 120 字')
    description = value.get('description', '')
    if not isinstance(description, str) or len(description) > 4000:
        raise ValueError('description 必須是最多 4000 字的文字')
    for key in ('params_schema', 'output_schema', 'input_schema'):
        value[key] = validate_schema(value.get(key, {'type': 'object'}))
    initial = value.get('initial_state', {})
    if not isinstance(initial, dict):
        raise ValueError('initial_state 必須是 JSON object')
    json_value(initial, 'initial_state', MAX_STATE)
    tests = value.get('tests', [])
    if not isinstance(tests, list) or len(tests) > 64:
        raise ValueError('tests 必須是最多 64 個測試的陣列')
    for case in tests:
        if not isinstance(case, dict) or not isinstance(case.get('payload'), dict):
            raise ValueError('每個 test 必須含 payload object')
        if 'expected' in case and (not isinstance(case['expected'], dict) or
                set(case['expected']) - {'outputs', 'events', 'metrics', 'state'}):
            raise ValueError('test expected 僅支援 outputs、events、metrics、state')
    origin = value.get('origin', 'manual')
    if origin not in ('manual', 'agent'):
        raise ValueError('origin 必須為 manual 或 agent')
    # Legacy definitions can omit capabilities. When supplied, keep the exact
    # bounded contract so application composition can verify upstream needs.
    if 'requirements' in value:
        requirements = value['requirements']
        if (not isinstance(requirements, dict)
                or set(requirements) != {'requires', 'provides'}):
            raise ValueError('requirements 必須包含 requires 與 provides 兩個能力清單')
        for key, entries in requirements.items():
            if (not isinstance(entries, list) or len(entries) > 16
                    or any(not isinstance(item, str) or not item.strip()
                           or len(item) > 64 for item in entries)):
                raise ValueError(f'requirements.{key} 必須是最多 16 個非空字串，每個最多 64 字')
    value.update(name=name, description=description, code_hash=digest,
                 initial_state=initial, tests=tests, origin=origin)
    value.pop('base_version', None)
    return value


def test_definition(definition, payloads=None, params=None):
    started = time.monotonic()
    results = []
    error = None
    try:
        definition = validate_definition(definition)
        if payloads is not None and (not isinstance(payloads, list) or
                any(not isinstance(value, dict) for value in payloads)):
            raise ValueError('payloads 必須是 JSON object 的陣列')
        if params is not None and not isinstance(params, dict):
            raise ValueError('params 必須是 JSON object')
        cases = definition['tests'] if payloads is None else [{'payload': value} for value in payloads]
        if not isinstance(cases, list) or not 1 <= len(cases) <= 64:
            raise ValueError('請提供 1 到 64 個測試 payload')
        state = copy.deepcopy(definition['initial_state'])
        with CustomRunner() as runner:
            for index, case in enumerate(cases):
                tick = time.monotonic()
                item = {'index': index, 'passed': False, 'result': None, 'error': None}
                try:
                    resolved = pixel_params(params or {}, definition['params_schema'],
                                            case['payload'].get('frame', {}))
                    result = runner.run(definition, case['payload'], state, resolved)
                    item['result'] = result
                    for key, expected in case.get('expected', {}).items():
                        if result[key] != expected:
                            raise ValueError(f'第 {index + 1} 筆 {key} 與 expected 不符')
                    state = result['state']
                    item['passed'] = True
                except ValueError as exc:
                    item['error'] = str(exc)
                    error = str(exc)
                item['elapsed_ms'] = round((time.monotonic() - tick) * 1000, 2)
                results.append(item)
                if error:
                    break
    except (ValueError, TypeError) as exc:
        error = str(exc)
    return {'passed': error is None and bool(results), 'results': results,
            'error': error, 'elapsed_ms': round((time.monotonic() - started) * 1000, 2)}


def get_definition(api, definition_id, version):
    with api.db() as connection:
        row = connection.execute('SELECT body FROM custom_node_versions WHERE id=? AND version=?',
                                 (definition_id, version)).fetchone()
    if row is None:
        raise HTTPException(404, '找不到自訂節點版本')
    return validate_definition(json.loads(row['body']))


def list_definitions(api):
    with api.db() as connection:
        rows = connection.execute('''SELECT v.body FROM custom_node_versions v
            JOIN (SELECT id, MAX(version) AS version FROM custom_node_versions GROUP BY id) latest
            ON v.id=latest.id AND v.version=latest.version ORDER BY v.rowid DESC''').fetchall()
    return [json.loads(row['body']) for row in rows]


def register(app, api):
    from .application_nodes import seed_definitions, standard_definitions

    bundled_ids = frozenset(item['id'] for item in standard_definitions())

    with api.db() as connection:
        connection.execute('''CREATE TABLE IF NOT EXISTS custom_node_versions(
            id TEXT NOT NULL, version INTEGER NOT NULL, body TEXT NOT NULL,
            PRIMARY KEY(id, version))''')
        seed_definitions(connection)

    @app.get('/api/custom-nodes/runner')
    def status():
        return runner_status()

    @app.post('/api/custom-nodes/test')
    def test(body: dict):
        return test_definition(body.get('definition'), body.get('payloads'), body.get('params'))

    @app.get('/api/custom-nodes')
    def definitions():
        return list_definitions(api)

    def save(body, definition_id=None):
        try:
            value = validate_definition(body)
            with api.db() as connection:
                connection.execute('BEGIN IMMEDIATE')
                if definition_id:
                    if definition_id in bundled_ids:
                        raise HTTPException(403, '系統內建節點不可直接修改，請建立副本')
                    row = connection.execute('SELECT MAX(version) AS version FROM custom_node_versions WHERE id=?',
                                             (definition_id,)).fetchone()
                    current = row['version']
                    if current is None:
                        raise HTTPException(404, '找不到自訂節點')
                    if body.get('base_version') is not None and body['base_version'] != current:
                        raise HTTPException(409, '節點已有新版本，請重新載入後再儲存')
                    version = current + 1
                else:
                    definition_id, version = uuid.uuid4().hex, 1
                value['provenance'] = {'kind': 'user'}
                value.update(id=definition_id, version=version, created_at=time.time())
                connection.execute('INSERT INTO custom_node_versions(id,version,body) VALUES(?,?,?)',
                                   (definition_id, version, json.dumps(value, ensure_ascii=False)))
            return value
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post('/api/custom-nodes')
    def create(body: dict):
        return save(body)

    @app.post('/api/custom-nodes/{definition_id}/versions')
    def update(definition_id: str, body: dict):
        return save(body, definition_id)

    @app.get('/api/custom-nodes/{definition_id}/versions/{version}')
    def detail(definition_id: str, version: int):
        return get_definition(api, definition_id, version)
