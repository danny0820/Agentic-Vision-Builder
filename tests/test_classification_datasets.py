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


@pytest.mark.parametrize('label_prefix,upload_prefix', [
    ('photos/batch/', 'photos/batch/'),
    ('', '原圖片/'),
    ('原圖片/批次,一/', '原圖片/批次,一/'),
])
def test_label_csv_export_import_feeds_classifier_training(workspace, monkeypatch, label_prefix, upload_prefix):
    import io
    import zipfile
    from backend import lifecycle
    client, _ = workspace
    labeled = good(client.post('/api/labels/datasets', json={
        'name': '三類標註', 'mode': 'classification', 'classes': ['螺絲', '螺帽', '墊片']}))
    originals = [(f'{label_prefix}{i}.png', png(i * 20)) for i in range(6)]
    images = good(client.post(f'/api/labels/datasets/{labeled["id"]}/images',
        files=[('files', (path, data, 'image/png')) for path, data in originals]))['images']
    for index, image in enumerate(images):
        good(client.put(f'/api/labels/datasets/{labeled["id"]}/images/{image["id"]}',
            json={'class_id': index // 2, 'reviewed': True}))
    with zipfile.ZipFile(io.BytesIO(client.get(f'/api/labels/datasets/{labeled["id"]}/export').content)) as archive:
        csv_data = archive.read('labels.csv')
    pid = good(client.post('/api/projects', json={'name': 'CSV training'}))['id']
    imported = good(client.post(f'/api/projects/{pid}/classification-datasets',
        data={'format': 'classification_csv'}, files=[('labels', ('labels.csv', csv_data, 'text/csv')),
            *[('files', (f'{upload_prefix}{i}.png', data, 'image/png'))
              for i, (_, data) in enumerate(originals)]]))
    assert imported['classes'] == {'螺絲': 2, '螺帽': 2, '墊片': 2}
    assert imported['image_count'] == 6
    weights = api.project_dir(pid) / 'trusted-test-weights.pt'
    weights.write_bytes(b'test stub')
    switch(client, pid, 'classifier', 'train', training={
        'dataset_id': imported['id'], 'train_ratio': .8, 'model_path': str(weights), 'device': 'cpu'})
    captured = []
    monkeypatch.setattr(lifecycle, 'execute_training', lambda jid, samples: captured.extend(samples))
    good(client.post(f'/api/projects/{pid}/train', json={'method': 'classifier'}))
    api.pool.submit(lambda: None).result(timeout=10)
    for name in imported['classes']:
        assert {r['split'] for r in captured if r['target']['classification_label'] == name} == {'train', 'validation'}


def csv_upload(client, pid, text, paths=None):
    paths = paths or ['photos/a.png', 'photos/b.png', 'photos/c.png', 'photos/d.png']
    return client.post(f'/api/projects/{pid}/classification-datasets', data={'format': 'classification_csv'},
        files=[('labels', ('labels.csv', text.encode('utf-8-sig'), 'text/csv')),
               *[('files', (path, png(i * 20), 'image/png')) for i, path in enumerate(paths)]])


@pytest.mark.parametrize('prefix', ['', 'photos/', 'parent/photos/'])
def test_csv_path_matching_preserves_relative_paths(workspace, prefix):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'paths'}))['id']
    csv = 'image_path,class_id,class_name\n' + ''.join(f'{prefix}{name}.png,{i//2},{["A","B"][i//2]}\n' for i,name in enumerate('abcd'))
    paths = [f'outer/{prefix}{name}.png' for name in 'abcd'] if prefix else None
    result = good(csv_upload(client, pid, csv, paths))
    assert result['classes'] == {'A': 2, 'B': 2}


@pytest.mark.parametrize('rows', [
    'a.png,0,A\nb.png,0,B\nc.png,1,B\nd.png,1,B\n',
    'a.png,0,A\nb.png,1,A\nc.png,2,B\nd.png,2,B\n',
    'a.png,0,A\na.png,0,A\nc.png,1,B\nd.png,1,B\n',
    '../a.png,0,A\nb.png,0,A\nc.png,1,B\nd.png,1,B\n',
    '/a.png,0,A\nb.png,0,A\nc.png,1,B\nd.png,1,B\n',
    'missing.png,0,A\nb.png,0,A\nc.png,1,B\nd.png,1,B\n',
    'a.png,-1,A\nb.png,0,A\nc.png,1,B\nd.png,1,B\n',
    'a.png,0,A\nb.png,0,A\nc.png,0,A\nd.png,0,A\n',
    'a.png,0,A\nb.png,1,B\nc.png,1,B\nd.png,1,B\n',
])
def test_csv_import_rejects_bad_pairings_and_cleans_pending(workspace, rows):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'invalid CSV'}))['id']
    response = csv_upload(client, pid, 'image_path,class_id,class_name\n' + rows)
    assert response.status_code == 422, response.text
    assert list((api.project_dir(pid) / 'classification-datasets').iterdir()) == []


def test_csv_does_not_guess_binary_labels_or_basename_matches(workspace):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'exact matching'}))['id']
    assert csv_upload(client, pid, 'image_path,label\na.png,normal\n').status_code == 422
    text = 'image_path,class_id,class_name\na.png,0,A\nb.png,0,A\nc.png,1,B\nd.png,1,B\n'
    assert csv_upload(client, pid, text, [f'photos/batch/{n}.png' for n in 'abcd']).status_code == 422
    ambiguous = 'image_path,class_id,class_name\nphotos/a.png,0,A\n'
    assert csv_upload(client, pid, ambiguous, ['photos/a.png', 'photos/photos/a.png']).status_code == 422
