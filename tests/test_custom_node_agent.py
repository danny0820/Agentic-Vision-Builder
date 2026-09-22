"""Generated Python is validated and tested, never reduced to a preset recipe."""

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from backend import custom_node_agent
from test_lifecycle import api, good, workspace


def generated(code=None):
    return {
        'explanation': '依物件數產生可修改的統計節點。',
        'definitions': [{
            'name': '我的乘數判斷', 'description': '實際 Python 程式',
            'code': code or ('def run(payload, state, params):\n'
                '    value = len(payload["objects"]) * params.get("multiplier", 3)\n'
                '    return {"outputs": {"value": value}, "state": {}, '
                '"events": [], "metrics": {"value": value}}\n'),
            'params_schema': {'type': 'object', 'properties': {
                'multiplier': {'type': 'integer', 'default': 3}}},
            'output_schema': {'type': 'object'}, 'initial_state': {},
            'tests': [{'payload': {'objects': [{}, {}]},
                       'expected': {'outputs': {'value': 6}}}],
            'purpose': 'generic',
            'requirements': {'requires': [], 'provides': []},
        }],
    }


@pytest.fixture
def generated_api(workspace, monkeypatch):
    from backend import agent_provider
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': '自訂規則'}))['id']
    app = FastAPI()
    custom_node_agent.register(app, api)
    monkeypatch.setattr(agent_provider, 'prepare_session', lambda root: SimpleNamespace(
        provider='openai', model='test-model'))
    calls, replies = [], []

    def complete(root, system, prompt, images, *, session, max_output_tokens=None):
        calls.append({**json.loads(prompt), 'max_output_tokens': max_output_tokens})
        item = replies.pop(0) if replies else generated()
        if isinstance(item, Exception):
            raise item
        return {'text': json.dumps(item), 'provider': 'openai', 'model': 'test-model'}

    monkeypatch.setattr(agent_provider, 'complete', complete)
    return TestClient(app), pid, calls, replies


def test_agent_generates_real_source_and_executes_sequence(generated_api):
    client, pid, calls, _ = generated_api
    result = good(client.post(f'/api/projects/{pid}/custom-node-agent', json={
        'prompt': '將每張影像的物件數乘以 3，程式可讓我自己修改。',
        'current_flow': {'nodes': [], 'edges': []},
    }))
    assert result['passed'] is True, result
    assert 'def run(' in result['definitions'][0]['code']
    assert result['definitions'][0]['origin'] == 'agent'
    assert result['tests'][0]['results'][0]['result']['outputs']['value'] == 6
    assert calls[0]['request'].startswith('將每張')
    assert calls[0]['available_models'] == []
    assert calls[0]['max_output_tokens'] == 32768
    assert result['definitions'][0].get('id') in (None, '')


def test_generated_node_without_capability_metadata_is_repaired(generated_api):
    client, pid, calls, replies = generated_api
    incomplete = generated()
    incomplete['definitions'][0].pop('requirements')
    replies.extend([incomplete, generated()])
    result = good(client.post(f'/api/projects/{pid}/custom-node-agent', json={
        'prompt': '建立統計節點'}))
    assert result['passed'] is True, result
    assert len(calls) == 2
    assert 'requirements' in calls[1]['repair']['errors'][0]
    assert result['definitions'][0]['requirements'] == {'requires': [], 'provides': []}


def test_generated_generic_contact_keeps_capabilities_when_saved(generated_api):
    from backend.application_nodes import standard_definitions
    from backend.application_agent import catalog
    client, pid, _, replies = generated_api
    contact = next(d for d in standard_definitions()
                   if d['id'] == 'application-line-contact-count')
    contact = {key: value for key, value in contact.items() if key != 'id'}
    replies.append({'explanation': '追蹤產品後，偵測框碰線即計數。', 'definitions': [contact]})
    result = good(client.post(f'/api/projects/{pid}/custom-node-agent', json={
        'prompt': '偵測框碰線就加一，同一產品只計算一次'}))
    assert result['passed'] is True, result
    generated_node = result['definitions'][0]
    assert generated_node['generation_purpose'] == 'generic'
    with TestClient(api.app) as project_client:
        saved = good(project_client.post('/api/custom-nodes', json=generated_node))
        restored = good(project_client.get(f'/api/custom-nodes/{saved["id"]}/versions/1'))
    assert restored['requirements'] == {
        'requires': ['tracking'], 'provides': ['count_metrics']}
    public = next(d for d in catalog(api, pid)['custom_nodes'] if d['id'] == saved['id'])
    assert public['purpose'] == 'generic'
    assert public['requirements'] == restored['requirements']


@pytest.mark.parametrize('requirements', [
    None, [], {}, {'requires': 'tracking', 'provides': []},
    {'requires': ['tracking'], 'provides': [], 'extra': []},
    {'requires': [None], 'provides': []},
    {'requires': [''], 'provides': []},
    {'requires': [' '], 'provides': []},
    {'requires': ['x' * 65], 'provides': []},
    {'requires': [f'capability-{i}' for i in range(17)], 'provides': []},
])
def test_saved_custom_node_rejects_malformed_or_unbounded_capabilities(requirements):
    from backend.custom_nodes import validate_definition
    definition = generated()['definitions'][0]
    definition['requirements'] = requirements
    with pytest.raises(ValueError, match='requirements'):
        validate_definition(definition)


def test_invalid_python_is_repaired_with_failure_feedback(generated_api):
    client, pid, calls, replies = generated_api
    replies.extend([generated('def broken(:'), generated()])
    result = good(client.post(f'/api/projects/{pid}/custom-node-agent', json={
        'prompt': '幫我建立一個統計節點'}))
    assert result['passed'] is True
    assert len(calls) == 2
    assert calls[1]['repair']['errors']
    assert result['repair_attempts'] == 1


def test_forever_failing_generation_stops_after_two_repairs(generated_api):
    client, pid, calls, replies = generated_api
    replies.extend([generated('def broken(:')] * 3)
    result = good(client.post(f'/api/projects/{pid}/custom-node-agent', json={
        'prompt': '建立節點'}))
    assert result['passed'] is False
    assert len(calls) == 3
    assert result['error']


def test_agent_edit_receives_existing_code_and_upstream_sample(generated_api):
    client, pid, calls, _ = generated_api
    original = generated()['definitions'][0]
    result = good(client.post(f'/api/projects/{pid}/custom-node-agent', json={
        'prompt': '請修改乘數', 'definition': original,
        'upstream_sample': {'objects': [{'object_id': 'product-a'}]},
    }))
    assert result['passed'] is True
    assert calls[0]['existing_definition']['code'] == original['code']
    assert calls[0]['upstream_sample']['objects'][0]['object_id'] == 'product-a'


def test_stale_project_revision_rejected_before_provider(generated_api):
    client, pid, calls, _ = generated_api
    response = client.post(f'/api/projects/{pid}/custom-node-agent', json={
        'prompt': '建立節點', 'base_revision': -1})
    assert response.status_code == 409
    assert calls == []


@pytest.mark.parametrize('code, expected', [
    ('import requests\ndef run(payload, state, params):\n    return {}', 'import'),
    ('def run(payload, state, params):\n    open("secret.txt")\n    return {}', 'open'),
    ('def run(payload, state, params):\n    value = payload["detections"]\n    return {}', 'payload'),
    ('def run(payload, state, params):\n    global previous\n    return {}', 'global'),
    ('def run(payload, state, params):\n    return eval(params["code"])', 'eval'),
])
def test_agent_preflight_identifies_unsupported_abi_and_runtime_calls(code, expected):
    assert hasattr(custom_node_agent, 'preflight_definition')
    result = custom_node_agent.preflight_definition({'code': code})
    assert result['passed'] is False
    assert any(expected in item['message'] and item['line'] for item in result['diagnostics'])


def test_agent_preflight_preserves_free_helpers_loops_and_named_upstream_outputs():
    assert hasattr(custom_node_agent, 'preflight_definition')
    result = custom_node_agent.preflight_definition({'code': '''import math
def area(box):
    return max(0, box[2]-box[0]) * max(0, box[3]-box[1])
def run(payload, state, params):
    values = []
    for item in payload.get('objects', []):
        if area(item['bbox']) > params.get('minimum_area', 10):
            values.append(item['object_id'])
    return {'outputs': {'selected': values, 'upstream': payload['outputs'].get('my-node', {})},
            'state': {}, 'events': [], 'metrics': {'selected': len(values)}}
'''})
    assert result['passed'] is True, result


def test_explicit_checks_cannot_be_satisfied_by_agent_declaring_generic(generated_api):
    client, pid, calls, replies = generated_api
    replies.extend([generated()] * 3)
    result = good(client.post(f'/api/projects/{pid}/custom-node-agent', json={
        'prompt': '建立可以真正跨越有限計數線的判斷節點', 'required_checks': ['crossing']}))
    assert result['passed'] is False
    assert result['required_checks'] == ['crossing']
    assert 'crossing' in result['error']
    assert calls[0]['required_checks'] == ['crossing']
    assert result['guidance_version']


def test_invalid_agent_source_is_retained_as_reviewable_draft(generated_api):
    client, pid, _, replies = generated_api
    replies.extend([generated('def broken(:')] * 3)
    result = good(client.post(f'/api/projects/{pid}/custom-node-agent', json={'prompt': '建立節點'}))
    assert result['passed'] is False
    assert result['drafts'][0]['code'] == 'def broken(:'
    assert result['diagnostics']


def test_generation_reports_missing_upstream_prerequisites_without_inventing_models(generated_api):
    client, pid, _, replies = generated_api
    replies.extend([generated()] * 3)
    result = good(client.post(f'/api/projects/{pid}/custom-node-agent', json={
        'prompt': '建立產品分類的信心門檻判斷', 'required_checks': ['classification'],
        'current_flow': {'nodes': [], 'edges': []}}))
    needs = result['prerequisites']
    assert any(item['node_kind'] == 'classifier' and not item['satisfied'] for item in needs)
    assert not any(item.get('artifact_id') for item in needs)


def test_prerequisites_tolerate_unvalidated_draft_node_shapes():
    result = custom_node_agent.prerequisites(['classification'], {'nodes': [
        {'data': None}, {'data': {'kind': []}}, {'data': {'kind': 'classifier', 'artifact_id': []}}]}, [])
    assert result[0]['satisfied'] is False


def test_repair_provider_failure_preserves_previous_editable_source(generated_api):
    client, pid, _, replies = generated_api
    replies.extend([generated('def broken(:'), HTTPException(502, 'provider temporarily unavailable')])
    result = good(client.post(f'/api/projects/{pid}/custom-node-agent', json={'prompt': '建立節點'}))
    assert result['passed'] is False
    assert result['drafts'][0]['code'] == 'def broken(:'
    assert result['tests'][0]['error']
    assert result['repair_attempts'] == 1
    assert result['attempts'][-1]['stage'] == 'provider'
    assert result['attempts'][-1]['status_code'] == 502


def test_first_provider_failure_without_source_keeps_existing_http_error(generated_api):
    client, pid, _, replies = generated_api
    replies.append(HTTPException(502, 'provider temporarily unavailable'))
    response = client.post(f'/api/projects/{pid}/custom-node-agent', json={'prompt': '建立節點'})
    assert response.status_code == 502
