import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from test_lifecycle import workspace, good, api
from backend.flow_data import external_training_samples


def upload_files(label='0 0.5 0.5 0.4 0.2', missing=False, split=False):
    files = []
    for i in range(4):
        key = f'{"train" if i < 2 else "val"}/{i}' if split else str(i)
        image = cv2.imencode('.png', np.full((24, 32, 3), 30 + i * 40, np.uint8))[1].tobytes()
        files.append(('images', (f'images/{key}.png', image, 'image/png')))
        if not missing or i:
            files.append(('labels', (f'labels/{key}.txt', label, 'text/plain')))
    return files


def send(client, pid, files):
    return client.post(f'/api/projects/{pid}/training-datasets/detector', files=files,
                       data={'format': 'yolo_folders', 'class_names': json.dumps({'0': 'part'}), 'train_ratio': '.75', 'seed': '4'})


@pytest.mark.parametrize('split', [False, True])
def test_yolo_folder_import_pairs_labels_and_materializes_server_images(workspace, split):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'yolo folders'}))['id']
    result = good(send(client, pid, upload_files(split=split)))
    samples = external_training_samples(result['dataset_path'], 'detector')
    assert len(samples) == 4
    assert {s['split'] for s in samples} == {'train', 'validation'}
    assert sum(s['split'] == 'train' for s in samples) == (2 if split else 3)
    for sample in samples:
        assert api.project_dir(pid) in Path(sample['external_path']).parents
        box = sample['target']['boxes'][0]
        assert box['label'] == 'part'
        assert [box[k] for k in ('x', 'y', 'w', 'h')] == pytest.approx([.3, .4, .4, .2])


@pytest.mark.parametrize('label,missing,message', [
    ('0 .5 .5 .4 .2', True, '缺少'),
    ('0 .5 .5 -1 .2', False, '物件框'),
    ('2 .5 .5 .4 .2', False, '類別'),
    ('0 nan .5 .4 .2', False, '物件框'),
    ('0 .5 .5 .4 .2 .9', False, '5'),
])
def test_invalid_yolo_import_is_atomic(workspace, label, missing, message):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'bad labels'}))['id']
    response = send(client, pid, upload_files(label, missing))
    assert response.status_code == 422, response.text
    assert message in response.text
    assert not list((api.project_dir(pid) / 'training-datasets').iterdir())


def test_empty_negative_label_and_training_export(workspace, tmp_path):
    from backend.training_data import prepare_dataset
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'negative labels'}))['id']
    files = upload_files()
    files[1] = ('labels', ('labels/0.txt', '', 'text/plain'))
    result = good(send(client, pid, files))
    samples = external_training_samples(result['dataset_path'], 'detector')
    assert sum(not s['target']['boxes'] for s in samples) == 1
    prepared = prepare_dataset('detector', [{**s, 'image_path': s['external_path']} for s in samples], tmp_path / 'prepared', {'size': 64})
    assert prepared['class_names'] == ['part']
    assert len(list((tmp_path / 'prepared' / 'labels').rglob('*.txt'))) == 4


@pytest.mark.parametrize('change,message', [
    ('extra', '找不到'), ('duplicate', '重複'), ('traversal', '路徑'),
    ('test', 'test'), ('duplicate_image', '重複圖片'),
])
def test_pairing_and_split_rejections_preserve_previous_import(workspace, change, message):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'preserve dataset'}))['id']
    original = good(send(client, pid, upload_files()))
    saved = Path(original['dataset_path']).read_bytes()
    files = upload_files()
    if change == 'extra':
        files.append(('labels', ('labels/extra.txt', '', 'text/plain')))
    elif change == 'duplicate':
        files.append(('images', ('images/0.jpg', files[0][1][1], 'image/jpeg')))
    elif change == 'traversal':
        files[0] = ('images', ('images/../0.png', files[0][1][1], 'image/png'))
    elif change == 'test':
        files[0] = ('images', ('images/test/0.png', files[0][1][1], 'image/png'))
        files[1] = ('labels', ('labels/test/0.txt', '0 .5 .5 .4 .2', 'text/plain'))
    else:
        files[2] = ('images', ('images/1.png', files[0][1][1], 'image/png'))
    response = send(client, pid, files)
    assert response.status_code == 422, response.text
    assert message in response.text
    assert Path(original['dataset_path']).read_bytes() == saved
    assert len(list((api.project_dir(pid) / 'training-datasets').iterdir())) == 1


@pytest.mark.parametrize('valid', [True, False])
def test_tiff_validation_does_not_persist_upload(workspace, valid):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'image preflight'}))['id']
    directory = api.project_dir(pid)
    before = set(directory.rglob('*'))
    content = cv2.imencode('.tiff', np.full((24, 32, 3), 80, np.uint8))[1].tobytes() if valid else b'broken'
    response = client.post(f'/api/projects/{pid}/training-image-check', files={'file': ('image.tiff', content, 'image/tiff')})
    assert response.status_code == (200 if valid else 422), response.text
    if valid:
        assert response.json() == {'width': 32, 'height': 24}
    assert set(directory.rglob('*')) == before
