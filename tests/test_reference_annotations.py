"""Independent classification/quality labels and explicit detection-review exports."""
import io
import json
import zipfile
import numpy as np
import pytest
from backend.contracts import Box
from test_inspection import client, new_demo










def test_edited_annotation_roundtrip_and_yolo_coordinates():
    p = new_demo(); pid = p['id']; image = p['images'][2]
    ann = {**image['annotation'], 'label':'NG', 'split':'train', 'detection_reviewed':True, 'boxes':[{'label':'刮痕', 'x':.2, 'y':.3, 'w':.1, 'h':.2}]}
    assert client.put(f'/api/projects/{pid}/images/{image["id"]}', json=ann).status_code == 200
    changed = client.get(f'/api/projects/{pid}').json()
    assert next(i for i in changed['images'] if i['id'] == image['id'])['annotation'] == ann
    with zipfile.ZipFile(io.BytesIO(client.get(f'/api/projects/{pid}/export').content)) as archive:
        parts = archive.read(f'yolo/labels/train/{image["id"]}.txt').decode().split()
        assert parts[0] == '0'
        assert list(map(float, parts[1:])) == pytest.approx([.25, .4, .1, .2])
        assert not any(p['golden_id'] in name for name in archive.namelist() if name.startswith('yolo/'))
        # NG images without boxes must not be exported as negative detection labels.
        assert not any(p['images'][4]['id'] in name for name in archive.namelist() if name.startswith('yolo/'))
        coco = json.loads(archive.read('coco.json'))
        assert coco['annotations'][0]['bbox'] == pytest.approx([96,96,48,64])
    ann['boxes'][0]['x'] = .95
    assert client.put(f'/api/projects/{pid}/images/{image["id"]}', json=ann).status_code == 422


def test_blank_box_class_rejected():
    with pytest.raises(ValueError):
        Box(x=0, y=0, w=.1, h=.1, label='   ')


def test_classification_quality_and_detection_review_remain_independent():
    project = new_demo()
    pid = project['id']
    image = project['images'][1]
    annotation = {**image['annotation'], 'label': 'OK', 'classification_label': 'scratched',
                  'detection_reviewed': False, 'split': 'validation'}
    response = client.put(f'/api/projects/{pid}/images/{image["id"]}', json=annotation)
    assert response.status_code == 200, response.text
    current = client.get(f'/api/projects/{pid}').json()
    actual = next(item['annotation'] for item in current['images'] if item['id'] == image['id'])
    assert actual == annotation
    with zipfile.ZipFile(io.BytesIO(client.get(f'/api/projects/{pid}/export').content)) as archive:
        assert f'yolo/labels/val/{image["id"]}.txt' not in archive.namelist()


def test_validation_export_never_substitutes_calibration_for_val():
    project = new_demo()
    pid = project['id']
    for image, split in zip(project['images'][1:3], ('validation', 'calibration')):
        annotation = {**image['annotation'], 'split': split, 'detection_reviewed': True,
                      'boxes': [{'label': 'part', 'x': .1, 'y': .2, 'w': .3, 'h': .4}]}
        response = client.put(f'/api/projects/{pid}/images/{image["id"]}', json=annotation)
        assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(client.get(f'/api/projects/{pid}/export').content)) as archive:
        assert f'yolo/labels/val/{project["images"][1]["id"]}.txt' in archive.namelist()
        assert f'yolo/labels/calibration/{project["images"][2]["id"]}.txt' in archive.namelist()
        yaml = archive.read('yolo/data.yaml').decode()
        assert 'val: images/val' in yaml and 'val: images/calibration' not in yaml


def test_dataset_review_does_not_require_or_change_workflow():
    from PIL import Image

    p = client.post('/api/projects', json={'name': '獨立標註'}).json()
    pid = p['id']
    p['workflow'] = {'nodes': [], 'edges': []}
    assert client.put(f'/api/projects/{pid}', json=p).status_code == 200
    before = client.get(f'/api/projects/{pid}').json()
    data = io.BytesIO()
    Image.new('RGB', (80, 60), 'gray').save(data, format='PNG')
    uploaded = client.post(f'/api/projects/{pid}/images', files={
        'file': ('review.png', data.getvalue(), 'image/png'),
    })
    assert uploaded.status_code == 200, uploaded.text
    iid = uploaded.json()['id']
    for label in ('OK', 'NG', 'unknown'):
        ann = {'label': label, 'split': 'train', 'group': '', 'boxes': [],
               'classification_label': None, 'detection_reviewed': False}
        assert client.put(f'/api/projects/{pid}/images/{iid}', json=ann).status_code == 200
        current = client.get(f'/api/projects/{pid}').json()
        assert current['images'][0]['annotation'] == ann
        assert current['workflow'] == before['workflow']
        assert current['golden_id'] is None
        with zipfile.ZipFile(io.BytesIO(client.get(f'/api/projects/{pid}/export').content)) as archive:
            assert json.loads(archive.read('dataset.json'))[0]['annotation'] == ann
            label_file = f'yolo/labels/train/{iid}.txt'
            assert label_file not in archive.namelist()  # Quality OK is not object review.
        ann['detection_reviewed'] = True
        assert client.put(f'/api/projects/{pid}/images/{iid}', json=ann).status_code == 200
        with zipfile.ZipFile(io.BytesIO(client.get(f'/api/projects/{pid}/export').content)) as archive:
            assert archive.read(label_file) == b''
    assert current['revision'] > before['revision']


def test_review_export_requires_complete_review_and_splits_images():
    from PIL import Image

    pid = client.post('/api/projects', json={'name': '審核下載'}).json()['id']
    url = f'/api/projects/{pid}/review-export'
    assert client.get(url).status_code == 409
    ids = []
    for color in ('red', 'blue', 'green'):
        data = io.BytesIO()
        Image.new('RGB', (16, 12), color).save(data, format='PNG')
        r = client.post(f'/api/projects/{pid}/images', files={
            'file': ('same-name.png', data.getvalue(), 'image/png'),
        })
        assert r.status_code == 200
        ids.append(r.json()['id'])
    ann = {'label': 'OK', 'split': 'reference', 'group': '', 'boxes': []}
    for iid in ids[:2]:
        assert client.put(f'/api/projects/{pid}/images/{iid}', json=ann).status_code == 200
    # A filtered or partially reviewed dataset must never export as complete.
    assert client.get(url).status_code == 409
    assert client.put(f'/api/projects/{pid}/images/{ids[2]}', json={**ann, 'label': 'NG'}).status_code == 200
    response = client.get(url)
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        files = [name for name in archive.namelist() if not name.endswith('/')]
        assert len(files) == len(set(files)) == 3
        assert len([name for name in files if name.startswith('正常/')]) == 2
        assert len([name for name in files if name.startswith('異常/')]) == 1
        for iid in ids:
            name = next(name for name in files if iid in name)
            original = client.get(f'/api/projects/{pid}/images/{iid}/file').content
            assert archive.read(name) == original
    # Reclassification updates the folders; the now-empty folder still exists.
    assert client.put(f'/api/projects/{pid}/images/{ids[2]}', json=ann).status_code == 200
    with zipfile.ZipFile(io.BytesIO(client.get(url).content)) as archive:
        assert '異常/' in archive.namelist()
        assert not any(name.startswith('異常/') and name.endswith('.png') for name in archive.namelist())
    assert client.put(f'/api/projects/{pid}/images/{ids[2]}', json={**ann, 'label': 'unknown'}).status_code == 200
    assert client.get(url).status_code == 409
    assert client.delete(f'/api/projects/{pid}/images/{ids[2]}').status_code == 200
    with zipfile.ZipFile(io.BytesIO(client.get(url).content)) as archive:
        assert not any(ids[2] in name for name in archive.namelist())
