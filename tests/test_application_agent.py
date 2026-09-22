"""Application chat proposes editable graphs, using only real project resources."""
import hashlib
import json

import pytest

from test_workflow_agent import agent
from test_lifecycle import api, good, workspace
from test_pipelines import flow


def proposal(*kinds, **changes):
    return {'name': '產品應用', 'summary': '依需求組合節點。',
            **flow(*(kinds or ('input', 'detector', 'tracker', 'result'))), **changes}


def ask(client, pid, **fields):
    return client.post('/api/agent/chat', data={
        'prompt': '請建立產品應用流程', 'project_id': pid, **fields})


def project(client):
    return good(client.post('/api/projects', json={'name': '產品展示'}))['id']


def artifact(pid, method='detector'):
    from backend import lifecycle
    jid, identifier = api.uid(), api.uid()
    directory = api.project_dir(pid) / jid / 'artifact'
    directory.mkdir(parents=True)
    weights = b'test resource identity, not an inference model'
    (directory / 'model.pt').write_bytes(weights)
    value = {'id': identifier, 'job_id': jid, 'method': method, 'status': 'ready',
             'metadata': {'checkpoint_sha256': hashlib.sha256(weights).hexdigest(),
                          'class_names': ['apple', 'orange']},
             'sources': [], 'config': {'size': 64}}
    lifecycle.save_record('artifacts', pid, value)
    return value


def test_chat_returns_editable_application_draft_without_modifying_project(agent):
    client, projects, _, calls, responses = agent
    pid = project(projects)
    before = good(projects.get(f'/api/projects/{pid}'))
    responses.append({'message': '已準備應用草稿，請選模型。',
                      'application_recipe': proposal()})
    result = good(ask(client, pid))
    draft = result['application_plan']
    assert result['plan'] is None
    assert draft['project_id'] == pid
    assert draft['ready'] is False
    assert any('模型' in item for item in draft['todos'])
    assert [n['data']['kind'] for n in draft['nodes']] == ['input', 'detector', 'tracker', 'result']
    assert good(projects.get(f'/api/projects/{pid}')) == before
    assert good(projects.get(f'/api/projects/{pid}/pipelines')) == []
    context = json.loads(calls[-1]['prompt'])
    assert context['application']['project_id'] == pid
    assert context['application']['models'] == []


def test_chat_binds_real_models_and_saved_custom_nodes_then_pipeline_can_save(agent):
    client, projects, _, calls, responses = agent
    pid = project(projects)
    model = artifact(pid)
    definition = good(projects.post('/api/custom-nodes', json={
        'name': '自訂規則', 'code': 'def run(payload, state, params):\n    return {"outputs": {}, "state": state, "events": [], "metrics": {}}',
        'params_schema': {'type': 'object', 'properties': {
            'minimum': {'type': 'integer', 'default': 2}}, 'additionalProperties': False}}))
    suggested = proposal('input', 'detector', 'tracker', 'custom_logic', 'result')
    suggested['nodes'][1]['data']['artifact_id'] = model['id']
    suggested['nodes'][3]['data'].update(definition_id=definition['id'], definition_version=1)
    responses.append({'message': '可以載入畫布。', 'application_recipe': suggested})
    draft = good(ask(client, pid))['application_plan']
    assert draft['ready'] is True
    assert draft['nodes'][3]['data']['params'] == {'minimum': 2}
    saved = good(projects.post(f'/api/projects/{pid}/pipelines', json={
        key: draft[key] for key in ('name', 'nodes', 'edges')}))
    assert saved['nodes'][3]['data']['definition_snapshot']['code'] == definition['code']
    context = json.loads(calls[-1]['prompt'])['application']
    assert context['models'][0]['class_names'] == ['apple', 'orange']
    assert 'checkpoint_path' not in json.dumps(context)
    assert 'code' not in context['custom_nodes'][0]


def test_chat_can_save_roi_and_contact_count_using_catalog_capabilities(agent):
    client, projects, _, calls, responses = agent
    pid = project(projects)
    model = artifact(pid)
    from backend.application_nodes import standard_definitions
    contact = next(d for d in standard_definitions()
                   if d['id'] == 'application-line-contact-count')
    definition = good(projects.post('/api/custom-nodes', json=contact))
    suggested = proposal('input', 'detection_roi', 'detector', 'tracker',
                         'custom_logic', 'result')
    suggested['nodes'][1]['data']['params'] = {
        'roi': {'x': .2, 'y': .1, 'w': .6, 'h': .8}}
    suggested['nodes'][2]['data']['artifact_id'] = model['id']
    suggested['nodes'][4]['data'].update(
        definition_id=definition['id'], definition_version=1,
        params={'line': {'x1': .5, 'y1': .2, 'x2': .5, 'y2': .8}})
    responses.append({'message': '框選區域後以碰線規則計數。', 'application_recipe': suggested})
    draft = good(ask(client, pid))['application_plan']
    assert draft['ready'] is True
    saved = good(projects.post(f'/api/projects/{pid}/pipelines', json={
        key: draft[key] for key in ('name', 'nodes', 'edges')}))
    assert saved['nodes'][1]['data']['params']['roi'] == {
        'x': .2, 'y': .1, 'w': .6, 'h': .8}
    assert saved['nodes'][4]['data']['definition_snapshot']['requirements'] == {
        'requires': ['tracking'], 'provides': ['count_metrics']}
    context = json.loads(calls[-1]['prompt'])['application']
    assert context['custom_nodes'][0]['name'] == '碰線計數'


@pytest.mark.parametrize('invalid_roi', [
    {'roi': {'x': .8, 'y': .1, 'w': .4, 'h': .6}},
    {'roi': {'x': .1, 'y': .1, 'w': 0, 'h': .6}},
    {'roi': {'x': .1, 'y': .1, 'w': .4, 'h': .6}, 'mask_only': True},
])
def test_invalid_roi_proposals_are_repaired_before_loading(agent, invalid_roi):
    client, projects, _, calls, responses = agent
    pid = project(projects)
    suggested = proposal('input', 'detection_roi', 'detector', 'result')
    suggested['nodes'][1]['data']['params'] = invalid_roi
    responses.extend([{'message': '草稿', 'application_recipe': suggested},
                      {'message': '修正草稿', 'application_recipe': proposal()}])
    draft = good(ask(client, pid))['application_plan']
    assert len(calls) == 2
    assert [n['data']['kind'] for n in draft['nodes']] == ['input', 'detector', 'tracker', 'result']


@pytest.mark.parametrize('invalid', ['foreign_model', 'model_kind', 'definition', 'crop', 'branch', 'code', 'params'])
def test_invalid_application_graph_is_repaired_before_being_shown(agent, invalid):
    client, projects, _, calls, responses = agent
    pid = project(projects)
    suggested = proposal()
    if invalid == 'foreign_model':
        suggested['nodes'][1]['data']['artifact_id'] = artifact(project(projects))['id']
    elif invalid == 'model_kind':
        suggested['nodes'][1]['data']['artifact_id'] = artifact(pid, 'classifier')['id']
    elif invalid == 'definition':
        suggested = proposal('input', 'custom_logic', 'result')
        suggested['nodes'][1]['data'].update(definition_id='invented', definition_version=1)
    elif invalid == 'crop':
        suggested = proposal('input', 'detector', 'classifier', 'result')
    elif invalid == 'branch':
        suggested['edges'].append({'id': 'branch', 'source': 'n0', 'target': 'n3'})
    elif invalid == 'code':
        suggested['nodes'][1]['data']['code'] = 'print(1)'
    else:
        suggested['nodes'][1]['data']['params'] = {'confidence': 5}
    responses.extend([{'message': '草稿', 'application_recipe': suggested},
                      {'message': '修正後草稿', 'application_recipe': proposal()}])
    result = good(ask(client, pid))
    assert result['application_plan']['name'] == '產品應用'
    assert len(calls) == 2
    assert '前次驗證失敗' in calls[1]['prompt']


def test_application_history_and_current_draft_are_scoped_to_project(agent):
    client, projects, _, calls, responses = agent
    pid = project(projects)
    responses.append({'message': '草稿', 'application_recipe': proposal()})
    first = good(ask(client, pid))
    edited = proposal()
    edited['nodes'][1]['data']['params']['confidence'] = .6
    responses.append({'message': '門檻是 0.6。'})
    answer = good(ask(client, pid, previous_turn_id=first['id'],
                      application_context=json.dumps(edited)))
    assert answer['application_plan'] is None
    context = json.loads(calls[-1]['prompt'])
    assert context['previous_application_recipe']['name'] == '產品應用'
    assert context['application']['current_flow']['nodes'][1]['data']['params']['confidence'] == .6
    before_calls = len(calls)
    assert ask(client, project(projects), previous_turn_id=first['id']).status_code == 409
    assert len(calls) == before_calls


def test_nonfinite_or_executable_draft_context_rejected_before_provider(agent):
    client, projects, _, calls, _ = agent
    pid = project(projects)
    suggested = proposal()
    suggested['nodes'][1]['data']['params']['confidence'] = float('nan')
    assert ask(client, pid, application_context=json.dumps(suggested)).status_code == 422
    suggested = proposal()
    suggested['nodes'][1]['data']['definition_snapshot'] = {'code': 'do not send'}
    assert ask(client, pid, application_context=json.dumps(suggested)).status_code == 422
    assert not calls


def test_no_project_cannot_receive_application_proposal(agent):
    client, _, _, _, responses = agent
    responses.extend([{'message': '草稿', 'application_recipe': proposal()}] * 2)
    result = client.post('/api/agent/chat', data={'prompt': '建立應用'})
    assert result.status_code == 502


@pytest.mark.parametrize('purpose,kind', [('count', 'input'), ('crossing', 'detector'),
                                        ('classification', 'detector')])
def test_legacy_agent_nodes_require_their_real_upstream_capabilities(agent, purpose, kind):
    from backend.application_nodes import standard_definitions
    client, projects, _, calls, responses = agent
    pid = project(projects)
    definition = next(d for d in standard_definitions() if d['purpose'] == purpose)
    definition.pop('requirements')
    definition.pop('purpose')
    definition['generation_purpose'] = purpose
    definition['origin'] = 'agent'
    saved = good(projects.post('/api/custom-nodes', json=definition))
    suggested = proposal(*(['input', 'detector'] if kind == 'detector' else ['input']),
                         'custom_logic', 'result')
    suggested['nodes'][-2]['data'].update(definition_id=saved['id'], definition_version=1)
    responses.extend([{'message': '草稿', 'application_recipe': suggested}] * 2)
    assert ask(client, pid).status_code == 502
    assert '缺少上游能力' in calls[-1]['prompt']
    context = json.loads(calls[0]['prompt'])['application']
    assert context['custom_nodes'][0]['purpose'] == purpose


def test_generic_contact_node_requires_tracker_when_agent_composes_flow(agent):
    from backend.application_nodes import standard_definitions
    client, projects, _, calls, responses = agent
    pid = project(projects)
    definition = next(d for d in standard_definitions()
                      if d['id'] == 'application-line-contact-count')
    definition.pop('purpose')
    definition['generation_purpose'] = 'generic'
    definition['origin'] = 'agent'
    saved = good(projects.post('/api/custom-nodes', json=definition))
    suggested = proposal('input', 'detector', 'custom_logic', 'result')
    suggested['nodes'][-2]['data'].update(definition_id=saved['id'], definition_version=1)
    responses.extend([{'message': '草稿', 'application_recipe': suggested}] * 2)
    assert ask(client, pid).status_code == 502
    assert 'tracking' in calls[-1]['prompt']


def test_application_plan_order_follows_edges_not_array_order(agent):
    client, projects, _, _, responses = agent
    pid = project(projects)
    suggested = proposal()
    suggested['nodes'].reverse()
    responses.append({'message': '草稿', 'application_recipe': suggested})
    result = good(ask(client, pid))['application_plan']
    assert [n['data']['kind'] for n in result['nodes']] == ['input', 'detector', 'tracker', 'result']


@pytest.mark.parametrize('mistake', ['routes', 'thresholds', 'unknown_class', 'lost_classification'])
def test_classification_proposals_reject_parameters_or_upstream_that_cannot_run(agent, mistake):
    from backend.application_nodes import standard_definitions
    client, projects, _, _, responses = agent
    pid = project(projects)
    model = artifact(pid, 'classifier')
    definition = next(d for d in standard_definitions() if d['purpose'] == 'classification')
    saved = good(projects.post('/api/custom-nodes', json=definition))
    suggested = proposal(*(['input', 'classifier', 'detector', 'custom_logic', 'result']
                          if mistake == 'lost_classification' else ['input', 'classifier', 'custom_logic', 'result']))
    suggested['nodes'][1]['data']['artifact_id'] = model['id']
    params = {'routes': {'apple': 'apple'}}
    if mistake == 'routes':
        params['routes']['apple'] = None
    elif mistake == 'thresholds':
        params['thresholds'] = {'apple': 'invalid'}
    elif mistake == 'unknown_class':
        params['routes'] = {'invented_class': 'bin1'}
    suggested['nodes'][-2]['data'].update(definition_id=saved['id'], definition_version=1, params=params)
    responses.extend([{'message': '草稿', 'application_recipe': suggested}] * 2)
    assert ask(client, pid).status_code == 502
