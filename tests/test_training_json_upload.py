import json

import cv2
import numpy as np
import pytest

from test_lifecycle import workspace, good, api
from backend.flow_data import external_training_samples


@pytest.mark.parametrize('method', ['classifier', 'detector'])
def test_json_selection_imports_relative_images_and_annotations(workspace, method):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'json selection'}))['id']
    rows, files = [], []
    for i in range(4):
        target = {'classification_label': str(i % 2)} if method == 'classifier' else {'boxes': [{'label': 'part', 'x': .1, 'y': .2, 'w': .3, 'h': .4}]}
        rows.append({'image_path': f'./images/{i}.png', 'split': 'train' if i < 2 else 'validation', 'target': target})
        image = cv2.imencode('.png', np.full((32, 40, 3), 10 + i * 20, np.uint8))[1].tobytes()
        files.append(('images', (f'dataset/images/{i}.png', image, 'image/png')))
    files.append(('file', ('train.json', json.dumps({'samples': rows}), 'application/json')))
    result = good(client.post(f'/api/projects/{pid}/training-datasets/{method}', files=files))
    assert result['image_count'] == 4
    samples = external_training_samples(result['dataset_path'], method)
    assert [s['target'] for s in samples] == [row['target'] for row in rows]
    assert [s['split'] for s in samples] == ['train', 'train', 'validation', 'validation']
    assert all(api.project_dir(pid) in __import__('pathlib').Path(s['external_path']).parents for s in samples)


@pytest.mark.parametrize('body, message', [
    ('broken', 'JSON'),
    (json.dumps({'samples': [{'image_path': 'images/a.png', 'split': 'train', 'target': {'classification_label': 'a'}}]}), '圖片資料夾'),
    (json.dumps({'samples': [{'image_path': '../a.png', 'split': 'train', 'target': {'classification_label': 'a'}}]}), '路徑'),
])
def test_bad_json_or_missing_companion_images_is_atomic(workspace, body, message):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'bad json'}))['id']
    response = client.post(f'/api/projects/{pid}/training-datasets/classifier', files={'file': ('train.json', body, 'application/json')})
    assert response.status_code == 422, response.text
    assert message in response.text
    parent = api.project_dir(pid) / 'training-datasets'
    assert not parent.exists() or not list(parent.iterdir())
