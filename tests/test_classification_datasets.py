"""Folder imports feed real classification samples, with per-class holdouts."""
import cv2
import numpy as np
import pytest

from test_lifecycle import workspace, api, good, switch


def png(value):
    return cv2.imencode('.png', np.full((32, 40, 3), value, np.uint8))[1].tobytes()


def upload(client, pid, paths=None):
    paths = paths or [f'零件/{label}/batch/{i}.png' for label in ('正常', '刮傷') for i in range(5)]
    return client.post(f'/api/projects/{pid}/classification-datasets', files=[
        ('files', (path, png(i * 15), 'image/png')) for i, path in enumerate(paths)
    ])


def test_import_uses_direct_subfolders_and_persists_summary(workspace):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'folder input'}))['id']
    result = good(upload(client, pid))
    assert result['name'] == '零件'
    assert result['classes'] == {'刮傷': 5, '正常': 5}
    assert result['image_count'] == 10
    assert good(client.get(f'/api/projects/{pid}/classification-datasets/{result["id"]}')) == result
    project = switch(client, pid, 'classifier', 'train', training={'dataset_id': result['id'], 'train_ratio': .6})
    assert project['training']['dataset_id'] == result['id']
    assert project['training']['train_ratio'] == .6
    assert good(client.get(f'/api/projects/{pid}'))['images'] == []


def test_import_splits_each_class_reproducibly_and_feeds_training(workspace, monkeypatch):
    from backend import lifecycle
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'split'}))['id']
    result = good(upload(client, pid))
    weights = api.project_dir(pid) / 'trusted-test-weights.pt'
    weights.write_bytes(b'test stub')
    switch(client, pid, 'classifier', 'train', training={
        'dataset_id': result['id'], 'train_ratio': .6, 'model_path': str(weights), 'device': 'cpu'})
    captured = []
    monkeypatch.setattr(lifecycle, 'execute_training', lambda jid, samples: captured.append(samples))
    job = good(client.post(f'/api/projects/{pid}/train', json={'method': 'classifier'}))
    api.pool.submit(lambda: None).result(timeout=10)
    samples = captured[0]
    assert len(samples) == 10
    for label in ('正常', '刮傷'):
        rows = [s for s in samples if s['target']['classification_label'] == label]
        assert [s['split'] for s in rows].count('train') == 3
        assert [s['split'] for s in rows].count('validation') == 2
    from backend.classification_datasets import dataset_manifest
    from backend.flow_data import external_training_samples
    again = external_training_samples(str(dataset_manifest(pid, result['id'])), 'classifier', train_ratio=.6, seed=0)
    assert [(s['sha'], s['split']) for s in samples] == [(s['sha'], s['split']) for s in again]
    job.update(status='failed')
    api.put_job(job)


@pytest.mark.parametrize('paths, message', [
    (['root/a.png', 'root/b.png'], '子資料夾'),
    (['root/a/1.png', 'root/a/2.png'], '兩個'),
    (['root/a/1.png', 'root/b/2.png'], '至少 2'),
    (['root/../1.png', 'root/b/2.png'], '路徑'),
    (['root/a/1.png', 'other/b/2.png'], '同一個'),
])
def test_invalid_structure_does_not_leave_partial_dataset(workspace, paths, message):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'invalid'}))['id']
    response = upload(client, pid, paths)
    assert response.status_code == 422, response.text
    assert message in response.text
    directory = api.project_dir(pid) / 'classification-datasets'
    assert not directory.exists() or not list(directory.iterdir())


def test_repeated_content_and_broken_image_are_rejected(workspace):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'duplicates'}))['id']
    for content, message in [(png(0), '重複'), (b'broken', '有效')]:
        response = client.post(f'/api/projects/{pid}/classification-datasets', files=[
            ('files', ('root/a/1.png', png(0), 'image/png')),
            ('files', ('root/b/2.png', content, 'image/png')),
        ])
        assert response.status_code == 422, response.text
        assert message in response.text


def test_dataset_is_project_scoped_and_split_ratio_validated(workspace):
    client, _ = workspace
    first, second = [good(client.post('/api/projects', json={'name': name}))['id'] for name in ('a', 'b')]
    result = good(upload(client, first))
    assert client.get(f'/api/projects/{second}/classification-datasets/{result["id"]}').status_code == 404
    from backend.contracts import TrainingConfig
    for ratio in (0, 1, -1, float('nan')):
        with pytest.raises(ValueError):
            TrainingConfig(train_ratio=ratio)


@pytest.mark.parametrize('row', [None, {}, {'target': None},
    {'target': {'classification_label': 'a'}},
    {'target': {'classification_label': 'a'}, 'image_path': None}])
def test_malformed_folder_manifest_is_validation_error(tmp_path, row):
    import json
    from backend.flow_data import external_training_samples
    manifest = tmp_path / 'dataset.json'
    manifest.write_text(json.dumps({'format': 'classification_folders_v1', 'samples': [row]}), encoding='utf-8')
    with pytest.raises(ValueError):
        external_training_samples(str(manifest), 'classifier')


def test_import_processing_yields_to_other_api_requests(workspace, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from backend import classification_datasets
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'responsive import'}))['id']
    entered, release = threading.Event(), threading.Event()
    original = classification_datasets.persist_image
    def slow(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(classification_datasets, 'persist_image', slow)
    with client, ThreadPoolExecutor() as pool:
        pending = pool.submit(upload, client, pid)
        try:
            assert entered.wait(5)
            response = pool.submit(client.get, f'/api/projects/{pid}').result(timeout=1)
            assert response.status_code == 200
        finally:
            release.set()
        good(pending.result(timeout=10))
