"""Version lifecycle contracts plus opt-in real supervised API smoke.

PatchCore tests use controlled numerical features; no accuracy is implied.
Each test owns a fresh SQLite database and waits for its background jobs.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

if 'backend.main' not in sys.modules:
    os.environ['INSPECTFLOW_DATA'] = tempfile.mkdtemp(prefix='inspectflow-lifecycle-import-')

from backend import main as api, lifecycle, patchcore, supervised
from backend.contracts import Annotation


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    api.pool.submit(lambda: None).result(timeout=30)
    with api.db() as connection:
        schema = [row['sql'] for row in connection.execute(
            "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY type DESC"
        )]
    runtime = tmp_path / 'runtime'
    runtime.mkdir()
    monkeypatch.setattr(api, 'ROOT', runtime)
    with api.db() as connection:
        for statement in schema:
            connection.execute(statement)
    client = TestClient(api.app)
    yield client, runtime
    api.pool.submit(lambda: None).result(timeout=120)


def good(response):
    assert response.status_code == 200, response.text
    return response.json()


def wait_job(client, response, timeout=60):
    job = good(response)
    deadline = time.monotonic() + timeout
    while job['status'] in ('queued', 'running') and time.monotonic() < deadline:
        time.sleep(.01)
        job = good(client.get(f'/api/jobs/{job["id"]}'))
    assert job['status'] not in ('queued', 'running'), job
    return job


def switch(client, pid, method, mode, **changes):
    current = good(client.get(f'/api/projects/{pid}'))
    target = current['workspaces'].get(f'{method}:{mode}', {})
    current.update(copy.deepcopy(target))
    current.update(method=method, mode=mode, **changes)
    return good(client.put(f'/api/projects/{pid}', json=current))


def add_samples(pid, supervised_data=False):
    rng = np.random.default_rng(31)
    spec = ([('train', index % 2) for index in range(8)]
            + [('validation', index % 2) for index in range(4)]
            if supervised_data else [('train', 0), ('train', 0)])
    spec += [('calibration', 0), ('calibration', 1), ('test', 0), ('test', 1)]
    ids = []
    for index, (split, label) in enumerate(spec):
        image = rng.integers(0, 15, (64, 96, 3), dtype=np.uint8)
        image += 200 if label else 20 + index
        annotation = Annotation(
            label='NG' if label else 'OK', split=split, group=f'part-{index}',
            classification_label='scratch' if label else 'normal',
            detection_reviewed=True,
            boxes=[{'x': .25, 'y': .25, 'w': .5, 'h': .5,
                    'label': 'scratch' if label else 'normal'}] if supervised_data else [],
        )
        ids.append(api.add_image(pid, f'{split}-{index}.png', image, annotation))
    return ids


@pytest.fixture
def numerical_patchcore(workspace, tmp_path, monkeypatch):
    client, runtime = workspace
    weights = tmp_path / 'trusted_fixture_weights.pt'
    weights.write_bytes(b'controlled features, not a pretrained model')
    calls = {'fit': 0, 'predict': 0}

    def fit(images, directory, config, progress, cancelled):
        calls['fit'] += 1
        values = []
        for index, image in enumerate(images):
            if cancelled():
                raise InterruptedError('cancelled')
            values.append(float(image.mean()))
            progress({'stage': 'features', 'progress': index + 1})
        np.save(directory / 'memory_bank.npy', np.asarray(values, dtype=np.float32), allow_pickle=False)
        metadata = {'model_signature': config['model_signature'], 'model_path': config['model_path'],
                    'bank_sha256': hashlib.sha256((directory / 'memory_bank.npy').read_bytes()).hexdigest(),
                    'vector_count': len(values), 'image_count': len(values)}
        (directory / 'manifest.json').write_text(json.dumps(metadata), encoding='utf-8')
        return metadata

    def validate_bank(directory, config):
        directory = Path(directory)
        metadata = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        if hashlib.sha256(Path(config['model_path']).read_bytes()).hexdigest() != metadata['model_signature']:
            raise ValueError('模型權重已变更')
        if hashlib.sha256((directory / 'memory_bank.npy').read_bytes()).hexdigest() != metadata['bank_sha256']:
            raise ValueError('記憶庫內容已變更')
        return metadata

    def predict(image, directory, config):
        calls['predict'] += 1
        validate_bank(directory, config)
        bank = np.load(Path(directory) / 'memory_bank.npy', allow_pickle=False)
        distance = min(abs(float(image.mean()) - float(value)) for value in bank) / 100
        return np.full(image.shape[:2], distance, dtype=np.float32), distance

    monkeypatch.setattr(patchcore, 'fit', fit)
    monkeypatch.setattr(patchcore, 'predict', predict)
    monkeypatch.setattr(patchcore, 'validate_bank', validate_bank)

    def make():
        pid = good(client.post('/api/projects', json={'name': '生命週期測試'}))['id']
        ids = add_samples(pid)
        switch(client, pid, 'patchcore', 'train', training={'model_path': str(weights), 'size': 64},
               roi={'x': .125, 'y': .125, 'w': .75, 'h': .75})
        training = wait_job(client, client.post(f'/api/projects/{pid}/train', json={'method': 'patchcore'}))
        assert training['status'] == 'completed', training
        artifact = good(client.get(f'/api/projects/{pid}/artifacts'))[0]
        assert artifact['id'] == training['artifact_id']
        calibration = wait_job(client, client.post(f'/api/projects/{pid}/calibration-runs', json={'artifact_id': artifact['id']}))
        assert calibration['status'] == 'completed', calibration
        assert not any(row.get('error') for row in calibration['results']), calibration
        rules = lifecycle.Rules(threshold=.5, pixel_threshold=.5, min_area=1).model_dump()
        report = good(client.post(f'/api/jobs/{calibration["id"]}/evaluate', json=rules))
        assert report['counts']['false_positive'] == report['counts']['missed'] == 0
        good(client.post(f'/api/jobs/{calibration["id"]}/calibrate', json=rules))
        version = good(client.post(f'/api/projects/{pid}/versions', json={
            'artifact_id': artifact['id'], 'name': 'v1', 'calibration_job_id': calibration['id'],
        }))
        good(client.post(f'/api/projects/{pid}/versions/{version["id"]}/activate'))
        switch(client, pid, 'patchcore', 'inference')
        return SimpleNamespace(client=client, runtime=runtime, pid=pid, images=ids,
                               training=training, artifact=artifact, calibration=calibration,
                               version=version, rules=rules, weights=weights, calls=calls)

    return make


def test_patchcore_complete_version_lifecycle_and_stored_score_recalibration(numerical_patchcore):
    state = numerical_patchcore()
    before = state.calls.copy()
    changed = {**state.rules, 'threshold': 3}
    report = good(state.client.post(f'/api/jobs/{state.calibration["id"]}/evaluate', json=changed))
    assert report['counts']['missed'] == 1
    assert state.calls == before, 'Recalibration must reuse stored scores, without feature inference'
    test = wait_job(state.client, state.client.post(f'/api/projects/{state.pid}/run', json={'split': 'test'}))
    assert test['status'] == 'completed'
    assert test['version_id'] == state.version['id']
    assert [row['decision'] for row in test['results']] == ['OK', 'NG']
    evaluated = good(state.client.post(f'/api/jobs/{test["id"]}/evaluate', json=state.rules))
    assert evaluated['metrics']['accuracy'] == 1 and evaluated['metrics']['image_auroc'] == 1


def test_train_v2_edits_cannot_change_inference_v1_recipe(numerical_patchcore):
    state = numerical_patchcore()
    frozen = copy.deepcopy(state.version['recipe'])
    switch(state.client, state.pid, 'patchcore', 'train',
           roi={'x': 0, 'y': 0, 'w': 1, 'h': 1}, threshold=99, pixel_threshold=99,
           training={'model_path': str(state.weights), 'size': 128, 'coreset_ratio': .5})
    switch(state.client, state.pid, 'patchcore', 'inference')
    test = wait_job(state.client, state.client.post(f'/api/projects/{state.pid}/run', json={'split': 'test'}))
    assert test['snapshot']['roi'] == frozen['roi']
    assert test['snapshot']['threshold'] == frozen['threshold'] == .5
    assert test['snapshot']['training']['size'] == 64
    assert state.calls['fit'] == 1


def test_test_set_cannot_tune_rules_or_publish_calibration(numerical_patchcore):
    state = numerical_patchcore()
    test = wait_job(state.client, state.client.post(f'/api/projects/{state.pid}/run', json={'split': 'test'}))
    changed = {**state.rules, 'threshold': 4}
    response = state.client.post(f'/api/jobs/{test["id"]}/evaluate', json=changed)
    assert response.status_code == 422 and '獨立測試設定已固定' in response.text
    response = state.client.post(f'/api/jobs/{test["id"]}/calibrate', json=state.rules)
    assert response.status_code == 422


def test_missing_and_foreign_versions_or_artifacts_are_rejected(numerical_patchcore):
    state = numerical_patchcore()
    other = good(state.client.post('/api/projects', json={'name': '隔離專案'}))['id']
    add_samples(other)
    switch(state.client, other, 'patchcore', 'inference')
    assert state.client.post(f'/api/projects/{other}/run', json={'split': 'test'}).status_code == 422
    for version_id in ('missing', state.version['id']):
        assert state.client.post(f'/api/projects/{other}/run', json={'version_id': version_id}).status_code == 404
        assert state.client.post(f'/api/projects/{other}/versions/{version_id}/activate').status_code == 404
    assert state.client.post(f'/api/projects/{other}/calibration-runs', json={'artifact_id': state.artifact['id']}).status_code == 404
    assert state.client.post(f'/api/projects/{other}/versions', json={'artifact_id': state.artifact['id'], 'name': 'bad'}).status_code == 404


@pytest.mark.parametrize('target', ['train_source', 'calibration_source', 'weights', 'bank'])
def test_corrupted_sources_or_weights_invalidate_saved_version(numerical_patchcore, target):
    state = numerical_patchcore()
    if target.endswith('source'):
        image_id = state.images[0 if target == 'train_source' else 2]
        path = state.runtime / state.pid / f'{image_id}.png'
    elif target == 'weights':
        path = state.weights
    else:
        path = state.runtime / state.pid / state.training['id'] / 'artifact' / 'memory_bank.npy'
    path.write_bytes(path.read_bytes() + b'changed')
    versions = good(state.client.get(f'/api/projects/{state.pid}/versions'))
    assert versions[0]['valid'] is False and versions[0]['reason']
    assert state.client.post(f'/api/projects/{state.pid}/versions/{state.version["id"]}/activate').status_code == 422
    assert state.client.post(f'/api/projects/{state.pid}/run', json={'split': 'test'}).status_code == 422


def test_calibration_source_annotation_change_blocks_publication(numerical_patchcore):
    state = numerical_patchcore()
    source = state.calibration['sources'][0]
    annotation = {**source['annotation'], 'label': 'NG'}
    good(state.client.put(f'/api/projects/{state.pid}/images/{source["id"]}', json=annotation))
    response = state.client.post(f'/api/projects/{state.pid}/versions', json={
        'artifact_id': state.artifact['id'], 'name': 'stale', 'calibration_job_id': state.calibration['id'],
    })
    assert response.status_code == 422 and '來源已移除／更正' in response.text


def test_inference_rejects_training_and_calibration_sources_as_test(numerical_patchcore):
    state = numerical_patchcore()
    for image_id in (state.images[0], state.images[2]):
        response = state.client.post(f'/api/projects/{state.pid}/run', json={'image_id': image_id, 'split': 'test'})
        assert response.status_code == 422 and '資料重複' in response.text


def imported_detector(workspace, tmp_path, monkeypatch, *, fail=False, roi=None, boxes=None, model_names=None, pid=None):
    client, runtime = workspace
    if pid is None:
        pid = good(client.post('/api/projects', json={'name': '偵測校準'}))['id']
        add_samples(pid)
    if boxes is not None:
        for item in api.list_images(pid):
            if item['annotation']['split'] == 'calibration':
                good(client.put(f'/api/projects/{pid}/images/{item["id"]}', json={**item['annotation'], 'boxes': boxes}))
    switch(client, pid, 'detector', 'train', training={'size': 64}, **({'roi': roi} if roi else {}))
    weights = tmp_path / 'trusted-detector.pt'
    weights.write_bytes(b'fake adapter weights')

    def predict(kind, image, size, **kwargs):
        if fail and image.mean() > 0:
            raise ValueError('controlled model failure')
        return {'detections': [{'bbox': [10., 10., 30., 30.], 'name': 'scratch',
                                'confidence': .9 if image.mean() > 100 else .15}]}

    monkeypatch.setattr(supervised, 'predict', predict)
    monkeypatch.setattr(supervised, 'load_model', lambda *args, **kwargs: SimpleNamespace(names=model_names or {0: 'scratch'}))
    artifact = good(client.post(f'/api/projects/{pid}/import-model', json={'method': 'detector', 'model_path': str(weights)}))
    job = wait_job(client, client.post(f'/api/projects/{pid}/calibration-runs', json={'artifact_id': artifact['id']}))
    return client, pid, artifact, job


def test_detector_can_lower_confidence_when_reevaluating_raw_predictions(workspace, tmp_path, monkeypatch):
    client, pid, artifact, job = imported_detector(workspace, tmp_path, monkeypatch)
    assert job['status'] == 'completed'
    normal = next(row for row in job['results'] if row['actual'] == 'OK')
    assert normal['detections'] == [] and normal['raw_detections'][0]['confidence'] == .15
    high = good(client.post(f'/api/jobs/{job["id"]}/evaluate', json={'confidence': .25}))
    low = good(client.post(f'/api/jobs/{job["id"]}/evaluate', json={'confidence': .1}))
    assert high['counts']['false_positive'] == 0
    assert low['counts']['false_positive'] == 1


def test_imported_recognition_version_requires_successful_trial_outputs(workspace, tmp_path, monkeypatch):
    client, pid, artifact, job = imported_detector(workspace, tmp_path, monkeypatch, fail=True)
    assert job['status'] == 'completed' and all(row.get('error') for row in job['results'])
    response = client.post(f'/api/projects/{pid}/versions', json={
        'artifact_id': artifact['id'], 'name': 'must not publish failed trial',
        'recognition_only': True, 'calibration_job_id': job['id'],
    })
    assert response.status_code == 422, response.text


def test_imported_recognition_trial_sources_remain_bound_to_version(workspace, tmp_path, monkeypatch):
    client, pid, artifact, job = imported_detector(workspace, tmp_path, monkeypatch)
    version = good(client.post(f'/api/projects/{pid}/versions', json={
        'artifact_id': artifact['id'], 'name': 'recognition with successful trial',
        'recognition_only': True, 'calibration_job_id': job['id'],
    }))
    assert version['calibration_sources'] == job['sources']
    source = job['sources'][0]
    good(client.put(f'/api/projects/{pid}/images/{source["id"]}', json={**source['annotation'], 'label': 'NG'}))
    assert good(client.get(f'/api/projects/{pid}/versions'))[0]['valid'] is False


def test_detector_metric_truth_excludes_objects_outside_frozen_roi(workspace, tmp_path, monkeypatch):
    boxes = [{'x': .328125, 'y': .328125, 'w': .15625, 'h': .15625, 'label': 'scratch'},
             {'x': .01, 'y': .01, 'w': .1, 'h': .1, 'label': 'scratch'}]
    client, pid, artifact, job = imported_detector(
        workspace, tmp_path, monkeypatch,
        roi={'x': .25, 'y': .25, 'w': .5, 'h': .5}, boxes=boxes,
    )
    report = good(client.post(f'/api/jobs/{job["id"]}/evaluate', json={'confidence': .1}))
    detection = report['metrics']['detection']
    assert detection['per_class']['scratch']['support'] == 2
    assert detection['recall'] == detection['map50_95'] == 1
    assert all(len(row['source_actual_boxes']) == 2 and len(row['actual_boxes']) == 1 for row in report['results'])


def test_detector_partial_roi_truth_is_reported_and_cannot_be_calibrated(workspace, tmp_path, monkeypatch):
    client, pid, artifact, job = imported_detector(
        workspace, tmp_path, monkeypatch,
        roi={'x': .25, 'y': .25, 'w': .5, 'h': .5},
        boxes=[{'x': .2, 'y': .3, 'w': .1, 'h': .1, 'label': 'scratch'}],
    )
    assert job['results'] and all(row.get('error') and 'ROI' in row['error'] for row in job['results'])
    assert client.post(f'/api/jobs/{job["id"]}/calibrate', json={'confidence': .1}).status_code == 422


def test_detector_metric_truth_respects_selected_class_scope(workspace, tmp_path, monkeypatch):
    boxes = [{'x': .15625, 'y': .15625, 'w': .3125, 'h': .3125, 'label': 'scratch'},
             {'x': .65, 'y': .65, 'w': .1, 'h': .1, 'label': 'normal'}]
    client, pid, artifact, job = imported_detector(
        workspace, tmp_path, monkeypatch, boxes=boxes, model_names={0: 'normal', 1: 'scratch'},
    )
    report = good(client.post(f'/api/jobs/{job["id"]}/evaluate', json={'confidence': .1, 'class_names': ['scratch']}))
    detection = report['metrics']['detection']
    assert set(detection['per_class']) == {'scratch'}
    assert detection['recall'] == detection['map50_95'] == 1
    assert all({box['label'] for box in row['actual_boxes']} == {'scratch'} for row in report['results'])


@pytest.mark.parametrize('device', ['mps', 'cuda:1', '1'])
def test_unsupported_supervised_training_devices_fail_before_queue(workspace, tmp_path, device):
    client, runtime = workspace
    pid = good(client.post('/api/projects', json={'name': 'device validation'}))['id']
    switch(client, pid, 'classifier', 'train')
    weights = tmp_path / 'existing.pt'
    weights.write_bytes(b'preflight only')
    response = client.post(f'/api/projects/{pid}/train', json={
        'method': 'classifier', 'config': {'model_path': str(weights), 'device': device},
    })
    assert response.status_code == 422 and 'CUDA GPU 0' in response.text
    assert good(client.get(f'/api/projects/{pid}'))['jobs'] == []


def test_auto_device_is_resolved_before_worker_request(workspace, tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    client, runtime = workspace
    pid = good(client.post('/api/projects', json={'name': 'automatic device'}))['id']
    add_samples(pid, supervised_data=True)
    switch(client, pid, 'classifier', 'train')
    weights = tmp_path / 'existing.pt'
    weights.write_bytes(b'preflight only')

    def capture_request(jid, samples):
        job = api.get_job(jid)
        assert job['config']['device'] == 'cpu'
        job.update(status='cancelled', error='Configuration-only fixture stops before training')
        api.put_job(job)

    monkeypatch.setattr(lifecycle, 'execute_training', capture_request)
    job = wait_job(client, client.post(f'/api/projects/{pid}/train', json={
        'method': 'classifier', 'config': {'model_path': str(weights), 'device': 'auto'},
    }))
    assert job['config']['device'] == 'cpu' and job['status'] == 'cancelled'


def test_unrelated_test_annotation_keeps_calibration_and_version(numerical_patchcore):
    state = numerical_patchcore()
    before = good(state.client.get(f'/api/projects/{state.pid}'))
    test_image = next(item for item in before['images'] if item['annotation']['split'] == 'test')
    good(state.client.put(f'/api/projects/{state.pid}/images/{test_image["id"]}', json={
        **test_image['annotation'], 'label': 'NG',
    }))
    after = good(state.client.get(f'/api/projects/{state.pid}'))
    assert after['calibration'] == before['calibration']
    assert after['calibrations']['patchcore'] == before['calibrations']['patchcore']
    assert good(state.client.get(f'/api/projects/{state.pid}/versions'))[0]['valid'] is True
    inference = wait_job(state.client, state.client.post(f'/api/projects/{state.pid}/run', json={'split': 'test'}))
    assert inference['status'] == 'completed' and not any(row.get('error') for row in inference['results'])


@pytest.mark.parametrize('source_index', [0, 2])
def test_dependent_source_edit_clears_only_affected_calibration(numerical_patchcore, source_index):
    state = numerical_patchcore()
    before = good(state.client.get(f'/api/projects/{state.pid}'))
    source = next(item for item in before['images'] if item['id'] == state.images[source_index])
    assert before['calibrations']['patchcore']['artifact_id'] == state.artifact['id']
    good(state.client.put(f'/api/projects/{state.pid}/images/{source["id"]}', json={**source['annotation'], 'label': 'NG'}))
    after = good(state.client.get(f'/api/projects/{state.pid}'))
    assert after['calibration'] is None
    assert not after['calibrations'].get('patchcore')
    assert good(state.client.get(f'/api/projects/{state.pid}/versions'))[0]['valid'] is False


def test_method_switching_preserves_separate_calibrations(numerical_patchcore, workspace, tmp_path, monkeypatch):
    state = numerical_patchcore()
    patchcore_calibration = good(state.client.get(f'/api/projects/{state.pid}'))['calibration']
    client, pid, detector_artifact, detector_trial = imported_detector(workspace, tmp_path, monkeypatch, pid=state.pid)
    good(client.post(f'/api/jobs/{detector_trial["id"]}/calibrate', json={'confidence': .25}))
    both = good(client.get(f'/api/projects/{pid}'))
    assert both['calibrations']['patchcore'] == patchcore_calibration
    assert both['calibrations']['detector']['artifact_id'] == detector_artifact['id']
    assert both['calibration']['artifact_id'] == detector_artifact['id']
    first = switch(client, pid, 'patchcore', 'train')
    assert first['calibration'] == patchcore_calibration
    second = switch(client, pid, 'detector', 'inference')
    assert second['calibration']['artifact_id'] == detector_artifact['id']
    # A PatchCore train-only source is unrelated to the imported detector trial.
    source = next(item for item in second['images'] if item['id'] == state.images[0])
    good(client.put(f'/api/projects/{pid}/images/{source["id"]}', json={**source['annotation'], 'label': 'NG'}))
    remaining = good(client.get(f'/api/projects/{pid}'))
    assert not remaining['calibrations'].get('patchcore')
    assert remaining['calibrations']['detector']['artifact_id'] == detector_artifact['id']
    assert remaining['calibration']['artifact_id'] == detector_artifact['id']


def test_old_dinov3_project_migrates_geometry_without_reusing_scores(workspace):
    client, runtime = workspace
    pid = good(client.post('/api/projects', json={'name': '舊版 DINO 專案'}))['id']
    image = np.full((64, 96, 3), 100, np.uint8)
    image[10:20, 15:30] = 200
    iid = api.add_image(pid, 'original-golden.png', image, Annotation(label='OK', split='reference'))
    old = good(client.get(f'/api/projects/{pid}'))
    old.update(method='dinov3', mode='inference', golden_id=iid,
               roi={'x': .1, 'y': .15, 'w': .8, 'h': .7},
               template_roi={'x': .15, 'y': .15, 'w': .2, 'h': .2},
               threshold=.04, pixel_threshold=.06,
               calibration={'threshold': .04, 'legacy_golden_score': True}, workspaces={})
    kinds = ['input', 'align', 'crop', 'dinov3', 'threshold', 'result']
    old['workflow'] = {
        'nodes': [{'id': f'old-{index}', 'position': {'x': index * 200, 'y': 0},
                   'data': {'kind': kind, 'label': kind, 'match_threshold': .93 if kind == 'align' else .7}}
                  for index, kind in enumerate(kinds)],
        'edges': [{'id': f'edge-{index}', 'source': f'old-{index}', 'target': f'old-{index + 1}'} for index in range(5)],
    }
    jid = 'historical_dino_result'
    history = {'id': jid, 'project_id': pid, 'method': 'dinov3', 'kind': 'inference',
               'status': 'completed', 'split': 'test', 'progress': 1, 'total': 1,
               'snapshot': copy.deepcopy(old), 'results': [{'image_id': iid, 'decision': 'NG', 'max_score': .11}],
               'node_outputs': [], 'created': 1}
    api.put_job(history)
    result_dir = runtime / pid / jid
    result_dir.mkdir()
    cv2.imwrite(str(result_dir / f'{iid}_overlay.png'), image)
    original_overlay = (result_dir / f'{iid}_overlay.png').read_bytes()
    with api.db() as connection:
        connection.execute('UPDATE projects SET body=? WHERE id=?', (json.dumps(old, ensure_ascii=False), pid))
    migrated = good(client.get(f'/api/projects/{pid}'))
    assert migrated['method'] == 'patchcore' and migrated['mode'] == 'train'
    assert migrated['migration_required'] is True
    assert migrated['threshold'] == migrated['pixel_threshold'] == 1
    assert migrated['calibration'] is None and not migrated['calibrations']
    assert migrated['roi'] == old['roi'] and migrated['template_roi'] == old['template_roi']
    assert migrated['golden_id'] == iid and len(migrated['images']) == 1
    align = next(node for node in migrated['workflow']['nodes'] if node['data']['kind'] == 'align')
    assert align['data']['match_threshold'] == .93
    assert not any(node['data']['kind'] == 'dinov3' for node in migrated['workflow']['nodes'])
    assert good(client.get(f'/api/jobs/{jid}')) == history
    output = client.get(f'/api/jobs/{jid}/images/{iid}/overlay')
    assert output.status_code == 200 and output.content == original_overlay
    saved = good(client.put(f'/api/projects/{pid}', json=migrated))
    assert saved['migration_required'] is False
    assert good(client.get(f'/api/jobs/{jid}')) == history


@pytest.mark.skipif(os.getenv('INSPECTFLOW_RUN_TRAINING_SMOKE') != '1', reason='Opt-in genuine local training API smoke')
@pytest.mark.parametrize('method', ['classifier', 'detector'])
def test_real_supervised_train_calibrate_publish_and_inference_api(workspace, method):
    client, runtime = workspace
    root = Path(__file__).resolve().parents[1]
    weights = root / 'models' / ('yolo11n-cls.pt' if method == 'classifier' else 'yolo11n.pt')
    if not weights.is_file():
        pytest.skip('Local trusted YOLO11 weights unavailable')
    pid = good(client.post('/api/projects', json={'name': f'{method} 真實訓練串接'}))['id']
    add_samples(pid, supervised_data=True)
    switch(client, pid, method, 'train', training={
        'model_path': str(weights), 'size': 64, 'epochs': 1, 'batch': 2, 'device': 'cpu',
    })
    training = wait_job(client, client.post(f'/api/projects/{pid}/train', json={'method': method}), timeout=180)
    assert training['status'] == 'completed', training
    artifact = good(client.get(f'/api/projects/{pid}/artifacts'))[0]
    assert artifact['metadata']['selected_epoch'] == 1
    assert artifact['metadata']['class_names'] == ['normal', 'scratch']
    calibration = wait_job(client, client.post(f'/api/projects/{pid}/calibration-runs', json={'artifact_id': artifact['id']}))
    assert calibration['status'] == 'completed' and not any(row.get('error') for row in calibration['results']), calibration
    rules = lifecycle.Rules(decision_enabled=False, normal_classes=['normal']).model_dump()
    good(client.post(f'/api/jobs/{calibration["id"]}/calibrate', json=rules))
    version = good(client.post(f'/api/projects/{pid}/versions', json={
        'artifact_id': artifact['id'], 'name': '真實一輪訓練驗證', 'recognition_only': True,
        'calibration_job_id': calibration['id'],
    }))
    good(client.post(f'/api/projects/{pid}/versions/{version["id"]}/activate'))
    switch(client, pid, method, 'inference')
    inference = wait_job(client, client.post(f'/api/projects/{pid}/run', json={'split': 'test'}))
    assert inference['status'] == 'completed' and len(inference['results']) == 2
    assert not any(row.get('error') for row in inference['results']), inference
    assert all(row['decision'] == 'UNSCORED' for row in inference['results'])
    assert inference['version_id'] == version['id']
    report = good(client.post(f'/api/jobs/{inference["id"]}/evaluate', json=version['rules']))
    assert report['counts']['unscored'] == 2
