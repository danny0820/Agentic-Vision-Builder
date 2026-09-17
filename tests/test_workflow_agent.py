"""Agent suggestions are bounded recipes, never executable model output."""

import base64
import io
import json
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend import workflow_agent
from backend.contracts import IMAGE_PROCESSING_KINDS, ImageSets, Workspace, Workflow, template, validate_flow
from test_lifecycle import api, good, workspace


def recipe(method='patchcore', **changes):
    return {'method': method, 'project_name': 'Agent 檢測', 'summary': '使用既有節點建立流程。',
            'align': False, 'processing': [], 'normal_classes': ['normal'], 'class_names': [],
            'expected_count': -1, 'observations': [], 'warnings': [], **changes}


@pytest.fixture
def agent(workspace, monkeypatch):
    from backend import agent_provider

    project_client, runtime = workspace
    application = FastAPI()
    workflow_agent.register(application, api)
    client = TestClient(application)
    calls = []
    responses = []

    def complete(root, system, prompt, images, *, session=None):
        calls.append({'root': root, 'system': system, 'prompt': prompt, 'images': images, 'session': session})
        value = responses.pop(0) if responses else recipe()
        if isinstance(value, Exception):
            raise value
        return {'text': value if isinstance(value, str) else json.dumps(value),
                'provider': 'openai', 'model': 'test-model'}

    monkeypatch.setattr(agent_provider, 'complete', complete)
    monkeypatch.setattr(agent_provider, 'prepare_session', lambda root: SimpleNamespace(
        provider='openai', model='test-model'))
    return client, project_client, runtime, calls, responses


def generate(client, **data):
    return client.post('/api/agent/plans', data={'prompt': '找出零件瑕疵', **data})


def image_bytes(size=(80, 40), format='PNG', **options):
    buffer = io.BytesIO()
    Image.new('RGB', size, 'gold').save(buffer, format=format, **options)
    return buffer.getvalue()


@pytest.mark.parametrize('method', ['patchcore', 'classifier', 'detector'])
def test_text_plan_builds_both_supported_workflows_without_running_jobs(agent, method):
    client, project_client, _, calls, responses = agent
    responses.append(recipe(method, class_names=['part'] if method == 'detector' else [],
                            expected_count=4 if method == 'detector' else -1))
    plan = good(generate(client, method=method))
    assert plan['method'] == method
    assert plan['image_count'] == 0
    assert plan['provider'] == 'openai'
    assert plan['todos']
    for mode in ('train', 'inference'):
        flow = Workflow.model_validate(plan[f'{mode}_workflow'])
        kinds = [node.data.kind for node in validate_flow(flow)]
        assert ('train_' + method if mode == 'train' else method) in kinds
        assert kinds[0] == ('train_input' if mode == 'train' else 'input')
        assert kinds[-1] == ('publish' if mode == 'train' else 'result')
    if method == 'detector':
        nodes = plan['inference_workflow']['nodes']
        assert next(node['data']['class_names'] for node in nodes if node['data']['kind'] == 'detection_filter') == ['part']
        assert next(node['data']['expected_count'] for node in nodes if node['data']['kind'] == 'detection_decision') == 4
    assert len(calls) == 1
    assert good(project_client.get('/api/projects')) == []
    with api.db() as connection:
        for table in ('projects', 'images', 'jobs', 'artifacts', 'versions'):
            assert connection.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0] == 0


def test_processing_matches_and_is_inserted_after_crop_before_preprocess(agent):
    client, _, _, _, responses = agent
    processing = [{'kind': 'image_adjust', 'brightness': 10, 'contrast': 1.2},
                  {'kind': 'denoise', 'blur_kernel': 5}, {'kind': 'grayscale'},
                  {'kind': 'clahe', 'clip_limit': 2.2, 'tile_grid_size': 8}]
    responses.append(recipe(align=True, processing=processing))
    plan = good(generate(client))
    operations = []
    for mode in ('train', 'inference'):
        order = validate_flow(Workflow.model_validate(plan[f'{mode}_workflow']))
        kinds = [node.data.kind for node in order]
        assert kinds[kinds.index('crop') + 1:kinds.index('preprocess')] == [value['kind'] for value in processing]
        operations.append([node.data.model_dump() for node in order if node.data.kind in IMAGE_PROCESSING_KINDS])
    assert operations[0] == operations[1]
    assert '基準圖片' in plan['todos'][0]


def test_multimodal_references_are_rotated_resized_and_never_stored_as_dataset(agent):
    client, project_client, runtime, calls, _ = agent
    exif = Image.Exif()
    exif[274] = 6
    response = client.post('/api/agent/plans', files=[('files', (
        'reference.jpg', image_bytes((2000, 1000), 'JPEG', exif=exif), 'image/jpeg'))])
    plan = good(response)
    assert plan['image_count'] == 1
    sent = calls[0]['images'][0]
    assert sent['mime_type'] == 'image/jpeg'
    with Image.open(io.BytesIO(base64.b64decode(sent['data']))) as normalized:
        assert normalized.size == (640, 1280)
        assert normalized.mode == 'RGB'
        assert normalized.getexif().get(274) is None
    assert list(runtime.rglob('*.jpg')) == []
    assert list(runtime.rglob('*.png')) == []
    assert good(project_client.get('/api/projects')) == []
    with api.db() as connection:
        saved = connection.execute('SELECT body FROM agent_plans').fetchone()[0]
    assert sent['data'] not in saved
    assert 'reference.jpg' not in saved


@pytest.mark.parametrize('files', [
    [('files', ('bad.png', b'not an image', 'image/png'))],
    [('files', ('empty.png', b'', 'image/png'))],
    [('files', ('too-large.png', b'0' * (workflow_agent.MAX_IMAGE_BYTES + 1), 'image/png'))],
    [('files', (f'{index}.png', image_bytes(), 'image/png')) for index in range(5)],
    [('files', ('too-many-pixels.png', image_bytes((4001, 4000)), 'image/png'))],
])
def test_invalid_images_never_reach_provider(agent, files):
    client, _, _, calls, _ = agent
    assert client.post('/api/agent/plans', files=files).status_code == 422
    assert calls == []


@pytest.mark.parametrize('invalid', [
    {'code': 'print("do not execute")'},
    {'model_path': 'C:/secret/model.pt'},
    {'processing': [{'kind': 'shell', 'command': 'anything'}]},
    {'processing': [{'kind': 'denoise', 'blur_kernel': 4}]},
    {'processing': [{'kind': 'grayscale', 'code': 'anything'}]},
    {'processing': [{'kind': 'image_adjust', 'brightness': 999}]},
    {'expected_count': 2},
])
def test_invalid_model_settings_get_one_repair_and_never_reach_graph(agent, invalid):
    client, _, _, calls, responses = agent
    responses.extend([recipe(**invalid), recipe()])
    plan = good(generate(client))
    assert len(calls) == 2
    assert '前次驗證失敗' in calls[1]['prompt']
    assert all(node['data']['kind'] != 'shell' for node in plan['train_workflow']['nodes'])
    assert 'code' not in plan


def test_invalid_second_reply_fails_without_a_saved_plan(agent):
    client, _, _, calls, responses = agent
    responses.extend(['not JSON', json.dumps(recipe(code='execute something'))])
    result = generate(client)
    assert result.status_code == 502
    assert len(calls) == 2
    with api.db() as connection:
        exists = connection.execute("SELECT name FROM sqlite_master WHERE name='agent_plans'").fetchone()
        if exists:
            assert connection.execute('SELECT COUNT(*) FROM agent_plans').fetchone()[0] == 0


def test_explicit_method_is_not_silently_replaced(agent):
    client, _, _, calls, responses = agent
    responses.extend([recipe('patchcore'), recipe('detector')])
    assert good(generate(client, method='detector'))['method'] == 'detector'
    assert len(calls) == 2


def test_refinement_includes_prior_validated_recipe_without_applying_it(agent):
    client, project_client, _, calls, responses = agent
    first = good(generate(client))
    responses.append(recipe(processing=[{'kind': 'denoise', 'blur_kernel': 3}]))
    second = good(generate(client, prompt='增加降噪', previous_plan_id=first['id']))
    assert second['id'] != first['id']
    previous = json.loads(calls[1]['prompt'])['previous_validated_recipe']
    assert previous['method'] == first['method']
    assert previous['processing'] == []
    assert good(project_client.get('/api/projects')) == []
    assert generate(client, previous_plan_id='missing').status_code == 404


def test_unconfigured_provider_fails_without_fake_plan(agent):
    from fastapi import HTTPException

    client, _, _, calls, responses = agent
    responses.append(HTTPException(422, '請先設定 API'))
    result = generate(client)
    assert result.status_code == 422
    assert result.json()['detail'] == '請先設定 API'
    assert len(calls) == 1


@pytest.mark.parametrize('method', ['patchcore', 'classifier', 'detector'])
def test_apply_new_project_creates_both_flows_without_jobs_or_artifacts(agent, method):
    client, project_client, _, _, responses = agent
    responses.append(recipe(method))
    plan = good(generate(client))
    project = good(client.post(f'/api/agent/plans/{plan["id"]}/apply', json={'name': '新的檢測'}))
    assert project['name'] == '新的檢測'
    assert project['method'] == method
    assert project['mode'] == 'train'
    assert project['images'] == []
    assert project['jobs'] == []
    assert project['active_versions'] == {}
    assert project['calibrations'] == {}
    for mode in ('train', 'inference'):
        assert project['workspaces'][f'{method}:{mode}']['workflow'] == plan[f'{mode}_workflow']
        assert validate_flow(Workflow.model_validate(project['workspaces'][f'{method}:{mode}']['workflow']))
    with api.db() as connection:
        assert connection.execute('SELECT COUNT(*) FROM artifacts').fetchone()[0] == 0
    assert good(project_client.get(f'/api/projects/{project["id"]}'))['id'] == project['id']


def test_apply_existing_preserves_data_paths_other_methods_and_immutable_history(agent):
    client, project_client, _, _, responses = agent
    original = good(project_client.post('/api/projects', json={'name': 'Existing'}))
    pid = original['id']
    project = api.load_project(pid)
    for method in ('patchcore', 'classifier', 'detector'):
        for mode in ('train', 'inference'):
            key = f'{method}:{mode}'
            ws = Workspace(workflow=template(method, False, mode))
            ws.image_sets = ImageSets(train=[f'{method}-train'], calibration=[f'{method}-calibration'], test=[f'{method}-test'])
            ws.image_collections = ws.image_sets.model_copy(deep=True)
            ws.training.model_path = f'{method}-{mode}-trusted.pt'
            ws.training.dataset_path = f'{method}-{mode}-training.json'
            ws.training.size = 320
            project.workspaces[key] = ws
        project.active_versions[method] = f'{method}-version'
        project.calibrations[method] = {'artifact_id': f'{method}-artifact', 'method': method}
    # Active project state is the authority when load_project refreshes that workspace.
    active = project.workspaces['patchcore:train']
    project = type(project).model_validate({**project.model_dump(), **active.model_dump()})
    api.store_project(pid, project)
    with api.db() as connection:
        connection.execute('INSERT INTO versions VALUES(?,?,?)', ('patchcore-version', pid, '{"immutable":true}'))
        connection.execute('INSERT INTO artifacts VALUES(?,?,?)', ('patchcore-artifact', pid, '{"immutable":true}'))
    before = api.load_project(pid).model_dump()
    responses.append(recipe(processing=[{'kind': 'clahe'}]))
    plan = good(generate(client))
    applied = good(client.post(f'/api/agent/plans/{plan["id"]}/apply', json={
        'project_id': pid, 'expected_revision': before['revision']}))
    assert applied['name'] == 'Existing'
    assert applied['revision'] == before['revision'] + 1
    assert applied['calibration'] is None
    assert 'patchcore' not in applied['calibrations']
    assert 'patchcore' not in applied['active_versions']
    for method in ('classifier', 'detector'):
        assert applied['calibrations'][method] == before['calibrations'][method]
        assert applied['active_versions'][method] == before['active_versions'][method]
        for mode in ('train', 'inference'):
            assert applied['workspaces'][f'{method}:{mode}'] == before['workspaces'][f'{method}:{mode}']
    for mode in ('train', 'inference'):
        ws = applied['workspaces'][f'patchcore:{mode}']
        old = before['workspaces'][f'patchcore:{mode}']
        for key in ('training', 'image_sets', 'image_collections', 'roi', 'golden_id'):
            assert ws[key] == old[key]
        assert next(n['data']['size'] for n in ws['workflow']['nodes'] if n['data']['kind'] == 'preprocess') == 320
    with api.db() as connection:
        assert connection.execute('SELECT body FROM versions').fetchone()[0] == '{"immutable":true}'
        assert connection.execute('SELECT body FROM artifacts').fetchone()[0] == '{"immutable":true}'


def test_apply_rejects_stale_revision_and_own_running_jobs_atomically(agent):
    client, project_client, _, _, _ = agent
    project = good(project_client.post('/api/projects', json={'name': 'Busy'}))
    plan = good(generate(client))
    url = f'/api/agent/plans/{plan["id"]}/apply'
    body = {'project_id': project['id'], 'expected_revision': project['revision'] + 1}
    assert client.post(url, json=body).status_code == 409
    body['expected_revision'] = project['revision']
    for status in ('queued', 'running'):
        api.put_job({'id': 'busy', 'project_id': project['id'], 'status': status})
        assert client.post(url, json=body).status_code == 409
        assert api.load_project(project['id']).model_dump() == {
            key: value for key, value in project.items() if key not in ('id', 'images', 'jobs')}
    api.put_job({'id': 'busy', 'project_id': project['id'], 'status': 'completed'})
    api.put_job({'id': 'elsewhere', 'project_id': 'unrelated', 'status': 'running'})
    assert client.post(url, json=body).status_code == 200


def test_missing_deleted_and_invalid_apply_targets_do_not_create_projects(agent):
    client, project_client, _, _, _ = agent
    plan = good(generate(client))
    url = f'/api/agent/plans/{plan["id"]}/apply'
    for body in ({}, {'name': ' '}, {'project_id': 'x'}, {'project_id': 'x', 'expected_revision': 0, 'name': 'new'},
                 {'name': 'new', 'expected_revision': 0}, {'name': 'new', 'command': 'anything'}):
        assert client.post(url, json=body).status_code == 422
    assert client.post(url, json={'project_id': 'missing', 'expected_revision': 0}).status_code == 404
    project = good(project_client.post('/api/projects', json={'name': 'Deleted'}))
    good(project_client.delete(f'/api/projects/{project["id"]}'))
    assert client.post(url, json={'project_id': project['id'], 'expected_revision': project['revision']}).status_code == 404
    assert good(project_client.get('/api/projects')) == []


def test_input_limits_reject_before_calling_provider(agent):
    client, _, _, calls, _ = agent
    assert client.post('/api/agent/plans').status_code == 422
    assert generate(client, prompt=' ' * 5).status_code == 422
    assert generate(client, prompt='a' * 4001).status_code == 422
    assert generate(client, method='execute_code').status_code == 422
    assert calls == []


def test_nonfinite_revision_returns_422_instead_of_invalid_json_error(agent):
    client, _, _, _, _ = agent
    plan = good(generate(client))
    result = client.post(f'/api/agent/plans/{plan["id"]}/apply',
                         content='{"project_id":"missing","expected_revision":NaN}',
                         headers={'content-type': 'application/json'})
    assert result.status_code == 422


@pytest.mark.parametrize('expected', [
    {'expected_provider': 'gemini', 'expected_model': 'test-model'},
    {'expected_provider': 'openai', 'expected_model': 'changed-model'},
])
def test_displayed_destination_mismatch_never_sends_to_api(agent, expected):
    client, _, _, calls, _ = agent
    result = client.post('/api/agent/plans', data={'prompt': '檢查圖片', **expected},
                         files=[('files', ('reference.png', image_bytes(), 'image/png'))])
    assert result.status_code == 409
    assert calls == []


def test_repair_keeps_the_same_provider_session_after_configuration_switch(agent, monkeypatch):
    from backend import agent_provider

    client, _, _, _, _ = agent
    initial = SimpleNamespace(provider='openai', model='original-model')
    switched = SimpleNamespace(provider='gemini', model='other-model')
    state = {'current': initial, 'prepared': 0}
    sent = []

    def prepare(root):
        state['prepared'] += 1
        return state['current']

    def complete(root, system, prompt, images, *, session):
        sent.append({'session': session, 'images': images})
        state['current'] = switched
        return {'text': 'not JSON' if len(sent) == 1 else json.dumps(recipe()),
                'provider': session.provider, 'model': session.model}

    monkeypatch.setattr(agent_provider, 'prepare_session', prepare)
    monkeypatch.setattr(agent_provider, 'complete', complete)
    plan = good(client.post('/api/agent/plans', data={
        'expected_provider': 'openai', 'expected_model': 'original-model'},
        files=[('files', ('reference.png', image_bytes(), 'image/png'))]))
    assert state['prepared'] == 1
    assert len(sent) == 2
    assert sent[0]['session'] is initial and sent[1]['session'] is initial
    assert sent[0]['images'] == sent[1]['images']
    assert plan['provider'] == 'openai' and plan['model'] == 'original-model'


@pytest.mark.parametrize('method', ['classifier', 'detector'])
def test_agent_rules_survive_training_recipe_without_inheriting_draft_preprocessing(agent, method):
    from backend import lifecycle

    client, _, _, _, responses = agent
    responses.append(recipe(method, normal_classes=['acceptable'],
                            class_names=['screw'] if method == 'detector' else [],
                            expected_count=4 if method == 'detector' else -1,
                            processing=[{'kind': 'denoise', 'blur_kernel': 5}]))
    plan = good(generate(client))
    applied = good(client.post(f'/api/agent/plans/{plan["id"]}/apply', json={'name': 'Rule handoff'}))
    project = api.load_project(applied['id'])
    inference = project.workspaces[f'{method}:inference']
    for node in inference.workflow.nodes:
        if node.data.kind == 'denoise':
            node.data.blur_kernel = 11
        if node.data.kind in ('classification_decision', 'detection_filter'):
            node.data.confidence = .42
    original = project.model_dump()
    config = project.training.model_dump()
    config['size'] = 320
    frozen = lifecycle.inference_recipe(project, method, config)
    nodes = {node.data.kind: node.data for node in validate_flow(frozen.workflow)}
    assert nodes['denoise'].blur_kernel == 5
    assert nodes['preprocess'].size == 320
    if method == 'classifier':
        assert nodes['classification_decision'].normal_classes == ['acceptable']
        assert nodes['classification_decision'].confidence == .42
        assert nodes['classification_decision'].decision_enabled is False
    else:
        assert nodes['detection_filter'].class_names == ['screw']
        assert nodes['detection_filter'].confidence == .42
        assert nodes['detection_decision'].expected_count == 4
        assert nodes['detection_decision'].decision_enabled is False
    assert project.model_dump() == original


def test_plan_explains_both_flows_and_defaults_to_no_augmentation(agent):
    client, _, _, _, responses = agent
    responses.append(recipe('classifier'))
    plan = good(generate(client))
    assert plan['augmentation_assessment']['status'] == 'uncertain'
    assert plan['augmentation_assessment']['reason']
    for mode in ('train', 'inference'):
        steps = plan['explanations'][mode]
        assert {step['node_id'] for step in steps} == {n['id'] for n in plan[f'{mode}_workflow']['nodes']}
        assert all(step['description'] for step in steps)
        assert not any(n['data']['kind'].startswith('augment_') for n in plan[f'{mode}_workflow']['nodes'])
    assert '訓練資料' in plan['todos'][0]
    assert '正常類別' not in ' '.join(plan['todos'])


def suitable(**changes):
    return {'status': 'suitable', 'reason': '使用者確認變化符合實際拍攝情境，不改變類別與標註。',
            'orientation_invariant': True, 'color_invariant': True,
            'mixing_safe': True, 'fine_detail_sensitive': False, **changes}


@pytest.mark.parametrize('kind', ['augment_flip', 'augment_rotate', 'augment_color',
                                  'augment_mosaic', 'augment_mixup', 'augment_cutmix', 'augment_hsv'])
def test_agent_augmentation_nodes_train_only_with_default_probability(kind):
    r = workflow_agent.Recipe.model_validate(recipe('detector',
        augmentation_assessment=suitable(), augmentations=[{'kind': kind, 'reason': '此變化符合實際拍攝情境。'}]))
    flows = workflow_agent.flows_for(r)
    train = validate_flow(flows['train'])
    augmentation = next(n for n in train if n.data.kind == kind)
    assert augmentation.data.augment_probability == .15
    kinds = [n.data.kind for n in train]
    assert kinds.index('preprocess') < kinds.index(kind) < kinds.index('train_detector')
    assert not any(n.data.kind.startswith('augment_') for n in flows['inference'].nodes)


@pytest.mark.parametrize('changes', [
    {},
    {'augmentation_assessment': suitable(status='unsuitable')},
    {'augmentation_assessment': suitable(orientation_invariant=False)},
    {'augmentations': [{'kind': 'augment_flip', 'reason': ' ' }], 'augmentation_assessment': suitable()},
    {'augmentations': [{'kind': 'augment_hsv', 'reason': '色彩變化'}], 'augmentation_assessment': suitable(color_invariant=False)},
    {'augmentations': [{'kind': 'augment_mixup', 'reason': '混合場景'}], 'augmentation_assessment': suitable(fine_detail_sensitive=True)},
])
def test_agent_rejects_unjustified_or_unsafe_augmentation(changes):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        workflow_agent.Recipe.model_validate(recipe('detector',
            **{'augmentations': [{'kind': 'augment_flip', 'reason': '方向變化'}], **changes}))


@pytest.mark.parametrize('method', ['patchcore', 'classifier'])
def test_agent_rejects_unsupported_augmentation_methods(method):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        workflow_agent.Recipe.model_validate(recipe(method, augmentation_assessment=suitable(),
            augmentations=[{'kind': 'augment_mosaic', 'reason': '拼接场景'}]))


def test_augmented_plan_apply_matches_preview_and_explanation(agent):
    client, _, _, _, responses = agent
    responses.append(recipe('classifier', augmentation_assessment=suitable(),
                            augmentations=[{'kind': 'augment_rotate', 'rotation_angle': 180,
                                            'augment_probability': .1, 'reason': '工件可正反放置且類別不變。'}]))
    plan = good(generate(client))
    assert '10%' in next(x['description'] for x in plan['explanations']['train'] if x['kind'] == 'augment_rotate')
    project = good(client.post(f"/api/agent/plans/{plan['id']}/apply", json={'name': 'Augmentation plan'}))
    node = next(n for n in project['workflow']['nodes'] if n['data']['kind'] == 'augment_rotate')
    assert node['data']['rotation_angle'] == 180 and node['data']['augment_probability'] == .1
    assert not any(n['data']['kind'].startswith('augment_') for n in project['workspaces']['classifier:inference']['workflow']['nodes'])


@pytest.mark.parametrize('kind', ['augment_mosaic', 'augment_mixup', 'augment_cutmix'])
def test_fixed_count_tasks_never_receive_mixing(kind):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        workflow_agent.Recipe.model_validate(recipe('detector', expected_count=4,
            augmentation_assessment=suitable(), augmentations=[{'kind': kind, 'reason': '更多場景'}]))


@pytest.mark.parametrize('probability', [-.1, 0, 1.1, True, float('nan')])
def test_agent_rejects_invalid_augmentation_probability(probability):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        workflow_agent.Recipe.model_validate(recipe('classifier', augmentation_assessment=suitable(),
            augmentations=[{'kind': 'augment_flip', 'augment_probability': probability, 'reason': '方向不影響類別'}]))


def test_agent_rejects_duplicate_augmentation():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        workflow_agent.Recipe.model_validate(recipe('classifier', augmentation_assessment=suitable(),
            augmentations=[{'kind': 'augment_flip', 'reason': '方向不影響類別'}] * 2))


def test_direct_address_and_uncertain_augmentation_questions(agent):
    client, _, _, _, responses = agent
    responses.append(recipe('classifier', summary='建議使用者先建立基準。',
                            flow_explanation='請用戶確認類別。',
                            observations=['使用者提供了圖片。']))
    plan = good(generate(client, method='classifier'))
    assert plan['summary'] == '建議你先建立基準。'
    assert plan['flow_explanation'] == '請你確認類別。'
    assert 1 <= len(plan['questions']) <= 3
    assert all(q['options'] and q['question'] for q in plan['questions'])
    assert not any(n['data']['kind'].startswith('augment_') for n in plan['train_workflow']['nodes'])


def test_answers_preserve_initial_need_and_previous_answers(agent):
    client, _, _, calls, responses = agent
    responses.append(recipe('classifier'))
    first = good(generate(client, prompt='區分左右零件', method='classifier'))
    answer = {'question_id': first['questions'][0]['id'], 'answer': '左右翻轉會改變類別'}
    responses.append(recipe('classifier'))
    second = good(generate(client, prompt='', method='classifier', previous_plan_id=first['id'],
                           answers=json.dumps([answer])))
    context = json.loads(calls[-1]['prompt'])
    assert context['conversation'][0]['description'] == '區分左右零件'
    assert context['answers'][0]['answer'] == answer['answer']
    assert context['answers'][0]['question'] == first['questions'][0]['question']
    responses.append(recipe('classifier'))
    good(generate(client, prompt='顏色也不能改變', method='classifier', previous_plan_id=second['id']))
    context = json.loads(calls[-1]['prompt'])
    assert context['conversation'][1]['answers'][0]['answer'] == answer['answer']


def test_unknown_or_malformed_answers_do_not_call_provider(agent):
    client, _, _, calls, _ = agent
    first = good(generate(client))
    count = len(calls)
    for answers in ['broken', '[{"question_id":"missing","answer":"yes"}]',
                    '[{"question_id":"orientation","answer":" "}]']:
        result = generate(client, previous_plan_id=first['id'], answers=answers)
        assert result.status_code == 422
    assert len(calls) == count


def test_uncertain_answer_keeps_baseline_and_does_not_repeat_fallback(agent):
    client, _, _, _, responses = agent
    responses.append(recipe('classifier'))
    first = good(generate(client))
    answers = [{'question_id': q['id'], 'answer': '還不確定'} for q in first['questions']]
    responses.append(recipe('classifier'))
    second = good(generate(client, previous_plan_id=first['id'], answers=json.dumps(answers)))
    assert second['augmentation_assessment']['status'] == 'uncertain'
    assert second['questions'] == []
    assert not any(n['data']['kind'].startswith('augment_') for n in second['train_workflow']['nodes'])


def test_custom_question_answer_can_update_suitable_flow(agent):
    client, _, _, calls, responses = agent
    question = {'id': 'camera_angle', 'question': '你的零件在實際拍攝時會左右翻轉嗎？',
                'options': ['會，而且不影響類別', '不會', '還不確定']}
    responses.append(recipe('classifier', questions=[question]))
    first = good(generate(client))
    assert first['questions'] == [question]
    responses.append(recipe('classifier', augmentation_assessment=suitable(),
        augmentations=[{'kind': 'augment_flip', 'reason': '符合你已確認的拍攝方向變化。'}]))
    second = good(generate(client, previous_plan_id=first['id'], answers=json.dumps([
        {'question_id': 'camera_angle', 'answer': '會，而且不影響類別'}])))
    assert json.loads(calls[-1]['prompt'])['answers'][0]['question'] == question['question']
    assert second['questions'] == []
    flip = next(n['data'] for n in second['train_workflow']['nodes'] if n['data']['kind'] == 'augment_flip')
    assert flip['augment_probability'] == .15
    assert not any(n['data']['kind'].startswith('augment_') for n in second['inference_workflow']['nodes'])


def test_questions_cannot_be_combined_with_augmentation():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        workflow_agent.Recipe.model_validate(recipe('classifier', augmentation_assessment=suitable(),
            questions=[{'id': 'unknown', 'question': '方向重要嗎？', 'options': ['是', '否']}],
            augmentations=[{'kind': 'augment_flip', 'reason': '更多方向'}]))
