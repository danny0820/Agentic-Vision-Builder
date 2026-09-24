"""Real custom code execution in an isolated worker, plus immutable definitions."""

from contextlib import contextmanager
import copy
import importlib.util
import json
import os
import sqlite3
import time
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest


def modules():
    assert importlib.util.find_spec('backend.custom_runner'), 'custom runner has not been implemented'
    from backend import custom_nodes, custom_runner
    return custom_nodes, custom_runner


def definition(code=None, **changes):
    return {
        'name': '自由累計', 'description': 'Accumulate values chosen by the user',
        'code': code or '''def run(payload, state, params):
    total = state.get("total", 0) + payload["value"] * params.get("factor", 1)
    return {"outputs": {"total": total}, "state": {"total": total},
            "events": [], "metrics": {"count": total}}
''',
        'params_schema': {'type': 'object', 'properties': {
            'factor': {'type': 'number', 'default': 1}}},
        'output_schema': {'type': 'object', 'required': ['total'],
                          'properties': {'total': {'type': 'number'}}},
        'initial_state': {}, 'tests': [], 'origin': 'manual', **changes,
    }


@pytest.fixture
def isolated():
    _, runner = modules()
    status = runner.runner_status()
    if not status['ready']:
        pytest.skip('Actual isolation unavailable: ' + status['detail'])
    return runner


def test_definition_rejects_malformed_source_and_hash_tampering():
    nodes, _ = modules()
    with pytest.raises(ValueError, match='run'):
        nodes.validate_definition(definition('def another():\n    return {}'))
    saved = nodes.validate_definition(definition())
    assert len(saved['code_hash']) == 64
    saved['code'] += '\n# edited without updating content hash'
    with pytest.raises(ValueError, match='hash|雜湊'):
        nodes.validate_definition(saved)


def test_real_worker_carries_only_explicit_state_and_survives_multiple_calls(isolated):
    nodes, _ = modules()
    raw = nodes.validate_definition(definition())
    original_state = {'total': 8}
    with isolated.CustomRunner() as runner:
        first = runner.run(raw, {'value': 2}, original_state, {'factor': 3})
        second = runner.run(raw, {'value': 4}, first['state'], {})
    assert first['outputs'] == {'total': 14}
    assert second['metrics'] == {'count': 18}
    assert original_state == {'total': 8}


def test_real_worker_cannot_read_host_secret_or_use_network(isolated, tmp_path):
    nodes, _ = modules()
    secret = tmp_path / 'credential.txt'
    secret.write_text('never expose this credential')
    code = f'''def run(payload, state, params):
    import os, socket
    visible = os.path.exists({str(secret)!r})
    network = False
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=0.1)
        network = True
    except OSError:
        pass
    return {{"outputs": {{"visible": visible, "network": network,
                          "uid": os.getuid() if hasattr(os, 'getuid') else None}},
             "state": {{}}, "events": [], "metrics": {{}}}}
'''
    raw = nodes.validate_definition(definition(code, output_schema={}))
    with isolated.CustomRunner() as runner:
        result = runner.run(raw, {}, {}, {})
    assert result['outputs'] == {'visible': False, 'network': False,
                                 'uid': None if os.name == 'nt' else 65534}


def test_timeout_and_invalid_output_never_return_partial_state(isolated):
    nodes, _ = modules()
    bad = nodes.validate_definition(definition('''def run(payload, state, params):
    state["total"] = 999
    return {"outputs": {}, "state": state, "events": [], "metrics": {}}
'''))
    state = {'total': 2}
    with isolated.CustomRunner(timeout=0.2) as runner:
        with pytest.raises(ValueError, match='total'):
            runner.run(bad, {}, state, {})
        assert state == {'total': 2}
    with isolated.CustomRunner(timeout=0.2) as runner:
        infinite = nodes.validate_definition(definition('''def run(payload, state, params):
    while True:
        pass
'''))
        with pytest.raises(ValueError, match='逾時|timeout'):
            runner.run(infinite, {}, state, {})
        with pytest.raises(ValueError):
            runner.run(nodes.validate_definition(definition()), {'value': 1}, state, {})


def test_sequenced_tests_check_expected_results_and_reset_state(isolated):
    nodes, _ = modules()
    raw = definition(initial_state={'total': 10}, tests=[
        {'payload': {'value': 2}, 'expected': {'outputs': {'total': 12}}},
        {'payload': {'value': 3}, 'expected': {'metrics': {'count': 15}}},
    ])
    assert nodes.test_definition(raw)['passed'] is True
    assert nodes.test_definition(raw)['passed'] is True
    raw['tests'][1]['expected']['metrics']['count'] = 999
    failed = nodes.test_definition(raw)
    assert failed['passed'] is False
    assert len(failed['results']) == 2
    assert failed['results'][0]['result']['outputs'] == {'total': 12}
    assert failed['error']


def test_worker_blocks_process_creation_and_writes(isolated):
    nodes, _ = modules()
    raw = nodes.validate_definition(definition('''def run(payload, state, params):
    import os, subprocess, sys
    results = {}
    try:
        if hasattr(os, 'fork'):
            os.fork()
        else:
            subprocess.run([sys.executable, '-I', '-S', '-c', 'pass'], check=True)
        results["fork"] = True
    except OSError:
        results["fork"] = False
    try:
        target = (os.path.join(os.path.dirname(sys.executable), 'escape')
                  if os.name == 'nt' else '/tmp/escape')
        open(target, "w").write("data")
        results["write"] = True
    except OSError:
        results["write"] = False
    return {"outputs": results, "state": {}, "events": [], "metrics": {}}
''', output_schema={}))
    with isolated.CustomRunner() as runner:
        assert runner.run(raw, {}, {}, {})['outputs'] == {'fork': False, 'write': False}


def test_result_size_nan_and_exception_locations_are_enforced(isolated):
    nodes, _ = modules()
    for expression, message in [
        ('{"outputs": {}, "state": {"huge": "x" * 70000}, "events": [], "metrics": {}}', 'state'),
        ('{"outputs": {}, "state": {}, "events": [], "metrics": {"value": float("nan")}}', 'range|JSON'),
        ('1 / 0', 'line 2'),
    ]:
        raw = nodes.validate_definition(definition(
            'def run(payload, state, params):\n    return ' + expression, output_schema={}))
        with isolated.CustomRunner() as runner:
            with pytest.raises(ValueError, match=message):
                runner.run(raw, {}, {}, {})


def test_schema_rejects_wrong_params_and_defaults_are_applied(isolated):
    nodes, _ = modules()
    raw = nodes.validate_definition(definition(params_schema={'type': 'object',
        'required': ['factor'], 'properties': {'factor': {
            'type': 'number', 'default': 2, 'minimum': 0, 'maximum': 5}}}))
    with isolated.CustomRunner() as runner:
        assert runner.run(raw, {'value': 3}, {}, {})['outputs'] == {'total': 6}
        with pytest.raises(ValueError, match='params.factor'):
            runner.run(raw, {'value': 3}, {}, {'factor': 'invalid'})
        with pytest.raises(ValueError, match='params.factor'):
            runner.run(raw, {'value': 3}, {}, {'factor': 10})


def test_pipe_backpressure_is_included_in_call_timeout(isolated):
    nodes, _ = modules()
    raw = nodes.validate_definition(definition('''def run(payload, state, params):
    import json, os, time
    result = {"outputs": {}, "state": {}, "events": [], "metrics": {}}
    os.write(1, (json.dumps({"ok": True, "result": result}) + "\\n").encode())
    time.sleep(2)
    return result
''', output_schema={}))
    with isolated.CustomRunner(timeout=0.2) as runner:
        runner.run(raw, {}, {}, {})
        started = time.monotonic()
        with pytest.raises(ValueError, match='timeout|逾時'):
            runner.run(raw, {'large': 'x' * 200000}, {}, {})
        assert time.monotonic() - started < 1.2


def test_sequenced_tests_convert_normalized_line_like_runtime(isolated):
    nodes, _ = modules()
    raw = definition('''def run(payload, state, params):
    return {"outputs": {"line": params["line"]}, "state": {}, "events": [], "metrics": {}}
''', output_schema={}, params_schema={'type': 'object', 'properties': {
        'line': {'type': 'object', 'format': 'line',
                 'properties': {key: {'type': 'number', 'minimum': 0, 'maximum': 1}
                                for key in ('x1', 'y1', 'x2', 'y2')},
                 'default': {'x1': 0.2, 'y1': 0.5, 'x2': 0.8, 'y2': 0.5}}}},
        tests=[{'payload': {'frame': {'width': 100, 'height': 80}},
                'expected': {'outputs': {'line': {'x1': 20, 'y1': 40, 'x2': 80, 'y2': 40}}}}])
    result = nodes.test_definition(raw)
    assert result['passed'] is True, result


@pytest.mark.parametrize('payloads', [{'frame': {}}, 'wrong type', [None], [1]])
def test_malformed_test_inputs_return_failure_instead_of_crashing(payloads):
    nodes, _ = modules()
    result = nodes.test_definition(definition(), payloads=payloads)
    assert result['passed'] is False
    assert result['error']


def test_unavailable_isolation_fails_closed(monkeypatch):
    _, runner = modules()
    monkeypatch.setenv('INSPECTFLOW_CUSTOM_RUNNER', 'disabled')
    assert runner.runner_status()['ready'] is False
    with pytest.raises(ValueError, match='隔離|isolation|停用'):
        runner.CustomRunner()


def test_definitions_version_immutability_and_stale_edit_conflict(tmp_path):
    nodes, _ = modules()

    @contextmanager
    def db():
        connection = sqlite3.connect(tmp_path / 'nodes.sqlite')
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    app = FastAPI()
    nodes.register(app, SimpleNamespace(db=db))
    client = TestClient(app)
    created = client.post('/api/custom-nodes', json=definition())
    assert created.status_code == 200, created.text
    first = created.json()
    update = definition(name='Updated', base_version=first['version'])
    response = client.post(f'/api/custom-nodes/{first["id"]}/versions', json=update)
    assert response.status_code == 200, response.text
    second = response.json()
    assert second['version'] == first['version'] + 1
    assert second['id'] == first['id']
    historical = client.get(f'/api/custom-nodes/{first["id"]}/versions/1').json()
    assert historical['name'] == '自由累計'
    assert client.get('/api/custom-nodes').json()[0]['name'] == 'Updated'
    conflict = client.post(f'/api/custom-nodes/{first["id"]}/versions', json=update)
    assert conflict.status_code == 409
    invalid = client.post('/api/custom-nodes', json=definition('broken python'))
    assert invalid.status_code == 422
