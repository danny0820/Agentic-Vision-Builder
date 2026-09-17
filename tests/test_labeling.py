import io
import csv
import json
import sqlite3
import zipfile
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image


@pytest.fixture
def labels(tmp_path):
    from backend.labeling import register

    @contextmanager
    def db():
        connection = sqlite3.connect(tmp_path / 'inspectflow.sqlite')
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    app = FastAPI()
    api = SimpleNamespace(ROOT=tmp_path, db=db)
    register(app, api)
    with TestClient(app) as client:
        yield client, api


def good(response):
    assert response.is_success, response.text
    return response.json()


def png(size=(80, 40), color='red'):
    output = io.BytesIO()
    Image.new('RGB', size, color).save(output, format='PNG')
    return output.getvalue()


def make_dataset(client, mode='detection', classes=None):
    return good(client.post('/api/labels/datasets', json={
        'name': 'Independent dataset', 'mode': mode,
        'classes': classes if classes is not None else ['scratch', 'dent'],
    }))


def upload(client, did, files):
    return good(client.post(f'/api/labels/datasets/{did}/images', files=[
        ('files', (name, data, 'application/octet-stream')) for name, data in files
    ]))


def save_label(client, did, iid, **annotation):
    return client.put(f'/api/labels/datasets/{did}/images/{iid}', json=annotation)


def test_detection_roundtrip_and_yolo_export(labels):
    client, api = labels
    dataset = make_dataset(client)
    did = dataset['id']
    uploaded = upload(client, did, [('folder/a.png', png()), ('other/a.png', png()), ('pending.png', png())])
    assert uploaded['imported'] == 3 and uploaded['warnings'] == []
    first, second, _ = uploaded['images']
    assert (first['width'], first['height']) == (80, 40)
    assert client.get(first['url']).headers['content-type'].startswith('image/png')
    good(save_label(client, did, first['id'], boxes=[{'class_id': 1, 'x': .1, 'y': .2, 'w': .3, 'h': .4}], label=None, reviewed=True))
    good(save_label(client, did, second['id'], boxes=[], label=None, reviewed=True))
    detail = good(client.get(f'/api/labels/datasets/{did}'))
    assert detail['image_count'] == 3 and detail['labeled_count'] == 2
    summary = good(client.get('/api/labels/datasets'))[0]
    assert summary['labeled_count'] == 2 and 'images' not in summary
    with zipfile.ZipFile(io.BytesIO(client.get(f'/api/labels/datasets/{did}/export').content)) as archive:
        images = [name for name in archive.namelist() if name.startswith('images/')]
        annotations = [name for name in archive.namelist() if name.startswith('labels/')]
        assert images == []
        assert set(annotations) == {'labels/folder/a.txt', 'labels/other/a.txt'}
        values = [archive.read(name).decode() for name in annotations]
        assert '' in values
        fields = next(value for value in values if value).split()
        assert fields[0] == '1'
        assert [float(value) for value in fields[1:]] == pytest.approx([.25, .4, .3, .4])
        assert archive.read('classes.txt').decode().splitlines() == ['scratch', 'dent']
        metadata = json.loads(archive.read('data.yaml'))
        assert metadata['names'] == {'0': 'scratch', '1': 'dent'}
        assert 'train' not in metadata and 'val' not in metadata
    with api.db() as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert tables == {'label_datasets', 'label_images'}


def test_binary_roundtrip_export_and_isolation(labels):
    client, _ = labels
    first = make_dataset(client, 'binary', [])
    second = make_dataset(client, 'binary', [])
    images = upload(client, first['id'], [('a.png', png()), ('b.png', png()), ('c.png', png())])['images']
    for image, label in zip(images, ['normal', 'anomaly']):
        result = good(save_label(client, first['id'], image['id'], boxes=[], label=label, reviewed=True))
        assert result['label'] == label and result['reviewed']
    assert save_label(client, second['id'], images[0]['id'], boxes=[], label='normal', reviewed=True).status_code == 404
    assert client.get(f'/api/labels/datasets/{second["id"]}/images/{images[0]["id"]}/file').status_code == 404
    with zipfile.ZipFile(io.BytesIO(client.get(f'/api/labels/datasets/{first["id"]}/export').content)) as archive:
        assert not any(name.endswith('.png') for name in archive.namelist())
        rows = list(csv.DictReader(io.StringIO(archive.read('labels.csv').decode('utf-8-sig'))))
        assert rows == [{'image_path': 'a.png', 'label': 'normal'}, {'image_path': 'b.png', 'label': 'anomaly'}]
    assert good(client.get(f'/api/labels/datasets/{second["id"]}'))['image_count'] == 0


@pytest.mark.parametrize('box', [
    {'class_id': 2, 'x': 0, 'y': 0, 'w': .1, 'h': .1},
    {'class_id': -1, 'x': 0, 'y': 0, 'w': .1, 'h': .1},
    {'class_id': 0, 'x': -.1, 'y': 0, 'w': .1, 'h': .1},
    {'class_id': 0, 'x': .9, 'y': 0, 'w': .2, 'h': .1},
    {'class_id': 0, 'x': 0, 'y': .9, 'w': .1, 'h': .2},
    {'class_id': 0, 'x': 0, 'y': 0, 'w': 0, 'h': .1},
    {'class_id': 0, 'x': 'NaN', 'y': 0, 'w': .1, 'h': .1},
    {'class_id': 0, 'x': 0, 'y': 0, 'w': 'Infinity', 'h': .1},
])
def test_detection_rejects_invalid_boxes(labels, box):
    client, _ = labels
    dataset = make_dataset(client)
    image = upload(client, dataset['id'], [('a.png', png())])['images'][0]
    response = save_label(client, dataset['id'], image['id'], boxes=[box], label=None, reviewed=True)
    assert response.status_code == 422, response.text
    assert not good(client.get(f'/api/labels/datasets/{dataset["id"]}'))['images'][0]['reviewed']


def test_annotation_modes_and_class_indexes_are_validated(labels):
    client, _ = labels
    dataset = make_dataset(client)
    did = dataset['id']
    image = upload(client, did, [('a.png', png())])['images'][0]
    box = {'class_id': 1, 'x': 0, 'y': 0, 'w': 1, 'h': 1}
    good(save_label(client, did, image['id'], boxes=[box], label=None, reviewed=True))
    assert client.put(f'/api/labels/datasets/{did}', json={'classes': ['scratch']}).status_code == 422
    good(client.put(f'/api/labels/datasets/{did}', json={'classes': ['renamed scratch', 'dent', 'new']}))
    assert save_label(client, did, image['id'], boxes=[], label='normal', reviewed=True).status_code == 422
    binary = make_dataset(client, 'binary', [])
    image = upload(client, binary['id'], [('b.png', png())])['images'][0]
    assert save_label(client, binary['id'], image['id'], boxes=[box], label='normal', reviewed=True).status_code == 422
    assert save_label(client, binary['id'], image['id'], boxes=[], label=None, reviewed=True).status_code == 422
    assert client.get(f'/api/labels/datasets/{binary["id"]}/export').status_code == 422


def test_archive_upload_partial_warnings_and_safe_paths(labels):
    client, api = labels
    dataset = make_dataset(client)
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, 'w') as archive:
        archive.writestr('images/a.png', png())
        archive.writestr('nested/a.png', png(color='blue'))
        archive.writestr('../escape.png', png())
        archive.writestr('C:/absolute.png', png())
        archive.writestr('broken.png', b'not an image')
        archive.writestr('labels/a.txt', '0 .5 .5 .1 .1')
        archive.writestr('data.yaml', 'names: [scratch]')
    result = upload(client, dataset['id'], [('images.zip', payload.getvalue()), ('bad.zip', b'corrupt'), ('readme.pdf', b'pdf')])
    assert result['imported'] == 2 and len(result['warnings']) >= 5
    assert {image['name'] for image in result['images']} == {'images/a.png', 'nested/a.png'}
    assert not (api.ROOT.parent / 'escape.png').exists()
    assert all(path.parent.parent.name == 'labeling' for path in api.ROOT.rglob('*.png'))


def test_damaged_compressed_member_preserves_partial_upload_warning(labels):
    client, _ = labels
    dataset = make_dataset(client)
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('good.png', png())
        archive.writestr('bad.png', png())
        damaged = archive.getinfo('bad.png')
    payload = bytearray(output.getvalue())
    compressed_start = damaged.header_offset + 30 + len(damaged.filename.encode()) + len(damaged.extra)
    payload[compressed_start] = 0xff
    result = upload(client, dataset['id'], [('damaged.zip', bytes(payload))])
    assert result['imported'] == 1 and result['image_count'] == 1
    assert any('bad.png' in warning for warning in result['warnings'])


def test_upload_orientation_and_limits(labels, monkeypatch):
    from backend import labeling
    client, _ = labels
    dataset = make_dataset(client)
    jpeg = io.BytesIO()
    image = Image.new('RGB', (80, 40), 'red')
    exif = image.getexif()
    exif[274] = 6
    image.save(jpeg, format='JPEG', exif=exif)
    result = upload(client, dataset['id'], [('rotated.jpg', jpeg.getvalue())])
    assert (result['images'][0]['width'], result['images'][0]['height']) == (40, 80)
    monkeypatch.setattr(labeling, 'MAX_IMAGE_BYTES', 20)
    result = upload(client, dataset['id'], [('big.png', png())])
    assert result['imported'] == 0 and result['warnings']
    monkeypatch.setattr(labeling, 'MAX_IMAGE_BYTES', 100000)
    monkeypatch.setattr(labeling, 'MAX_IMAGE_PIXELS', 100)
    result = upload(client, dataset['id'], [('pixels.png', png())])
    assert result['imported'] == 0 and result['warnings']


def test_nonstandard_nan_json_is_a_validation_error(labels):
    client, _ = labels
    dataset = make_dataset(client)
    image = upload(client, dataset['id'], [('a.png', png())])['images'][0]
    response = client.put(f'/api/labels/datasets/{dataset["id"]}/images/{image["id"]}',
                          content='{"reviewed":true,"boxes":[{"class_id":0,"x":NaN,"y":0,"w":0.2,"h":0.2}]}',
                          headers={'content-type': 'application/json'})
    assert response.status_code == 422


def test_upload_count_and_expanded_archive_limits(labels, monkeypatch):
    from backend import labeling
    client, _ = labels
    dataset = make_dataset(client)
    monkeypatch.setattr(labeling, 'MAX_UPLOAD_FILES', 1)
    result = upload(client, dataset['id'], [('a.png', png()), ('b.png', png())])
    assert result['imported'] == 1 and result['warnings']
    monkeypatch.setattr(labeling, 'MAX_UPLOAD_FILES', 10)
    monkeypatch.setattr(labeling, 'MAX_EXPANDED_BYTES', len(png()) + 1)
    archive_file = io.BytesIO()
    with zipfile.ZipFile(archive_file, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('c.png', png())
        archive.writestr('d.png', png())
    result = upload(client, dataset['id'], [('two.zip', archive_file.getvalue())])
    assert result['imported'] == 1 and result['warnings']
    monkeypatch.setattr(labeling, 'MAX_DATASET_IMAGES', 2)
    result = upload(client, dataset['id'], [('third.png', png())])
    assert result['imported'] == 0 and result['warnings']


def test_deletion_and_persistence(labels):
    from backend.labeling import register
    client, api = labels
    dataset = make_dataset(client)
    did = dataset['id']
    images = upload(client, did, [('a.png', png()), ('b.png', png())])['images']
    good(save_label(client, did, images[0]['id'], boxes=[], label=None, reviewed=True))
    second_app = FastAPI()
    register(second_app, api)
    with TestClient(second_app) as reopened:
        assert good(reopened.get(f'/api/labels/datasets/{did}'))['labeled_count'] == 1
        assert reopened.delete(f'/api/labels/datasets/{did}/images/{images[0]["id"]}').is_success
        assert reopened.get(images[0]['url']).status_code == 404
        assert good(reopened.get(f'/api/labels/datasets/{did}'))['image_count'] == 1
        assert reopened.delete(f'/api/labels/datasets/{did}').is_success
        assert good(reopened.get('/api/labels/datasets')) == []
        assert reopened.get(f'/api/labels/datasets/{did}').status_code == 404
        assert reopened.get(images[1]['url']).status_code == 404


def test_multiclass_classification_roundtrip_and_labels_export(labels):
    client, _ = labels
    classes = ['螺絲', '螺帽', '墊片']
    dataset = make_dataset(client, 'classification', classes)
    did = dataset['id']
    images = upload(client, did, [(f'{i}.png', png()) for i in range(4)])['images']
    for index, image in enumerate(images[:3]):
        saved = good(save_label(client, did, image['id'], boxes=[], label=None, class_id=index, reviewed=True))
        assert saved['class_id'] == index and saved['label'] is None
    detail = good(client.get(f'/api/labels/datasets/{did}'))
    assert detail['classes'] == classes and detail['labeled_count'] == 3
    assert [i['class_id'] for i in detail['images']] == [0, 1, 2, None]
    with zipfile.ZipFile(io.BytesIO(client.get(f'/api/labels/datasets/{did}/export').content)) as archive:
        paths = [p for p in archive.namelist() if p.endswith('.png')]
        assert paths == []
        rows = list(csv.DictReader(io.StringIO(archive.read('labels.csv').decode('utf-8-sig'))))
        assert [r['class_name'] for r in rows] == classes
        assert [r['image_path'] for r in rows] == ['0.png', '1.png', '2.png']
        manifest = json.loads(archive.read('manifest.json'))
        assert [item['class_name'] for item in manifest['images']] == classes
    # Relabel and clear without creating a normal/anomaly assignment.
    saved = good(save_label(client, did, images[0]['id'], boxes=[], class_id=2, reviewed=True))
    assert saved['class_id'] == 2 and saved['label'] is None
    good(save_label(client, did, images[0]['id'], boxes=[], class_id=None, reviewed=False))
    assert good(client.get(f'/api/labels/datasets/{did}'))['labeled_count'] == 2


@pytest.mark.parametrize('annotation', [
    {'class_id': 3, 'reviewed': True}, {'class_id': -1, 'reviewed': True},
    {'class_id': True, 'reviewed': True}, {'class_id': '1', 'reviewed': True},
    {'class_id': None, 'reviewed': True}, {'class_id': 0, 'label': 'normal', 'reviewed': True},
    {'class_id': 0, 'boxes': [{'class_id': 0, 'x': 0, 'y': 0, 'w': 1, 'h': 1}], 'reviewed': True},
])
def test_classification_rejects_invalid_and_binary_annotations(labels, annotation):
    client, _ = labels
    dataset = make_dataset(client, 'classification', ['A', 'B', 'C'])
    image = upload(client, dataset['id'], [('image.png', png())])['images'][0]
    assert save_label(client, dataset['id'], image['id'], **annotation).status_code == 422


@pytest.mark.parametrize('classes', [[], ['A', 'A'], ['A', 'a'], ['../escape'], ['a/b'], ['a\\b'], ['.'], ['..'], ['CON'], ['name.'], ['manifest.json']])
def test_classification_classes_are_safe_export_folders(labels, classes):
    client, _ = labels
    response = client.post('/api/labels/datasets', json={'name': '分類', 'mode': 'classification', 'classes': classes})
    assert response.status_code == 422


def test_classification_class_updates_keep_stable_ids(labels):
    client, _ = labels
    dataset = make_dataset(client, 'classification', ['A', 'B', 'C'])
    did = dataset['id']
    image = upload(client, did, [('image.png', png())])['images'][0]
    good(save_label(client, did, image['id'], class_id=2, reviewed=True))
    assert client.put(f'/api/labels/datasets/{did}', json={'classes': ['A', 'B']}).status_code == 422
    assert client.put(f'/api/labels/datasets/{did}', json={'classes': ['A', 'B', '../C']}).status_code == 422
    updated = good(client.put(f'/api/labels/datasets/{did}', json={'classes': ['A', 'B', '圓形', 'D']}))
    assert updated['images'][0]['class_id'] == 2
    with zipfile.ZipFile(io.BytesIO(client.get(f'/api/labels/datasets/{did}/export').content)) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read('labels.csv').decode('utf-8-sig'))))
        assert rows[0]['class_name'] == '圓形' and rows[0]['class_id'] == '2'


@pytest.mark.parametrize('mode', ['binary', 'detection'])
def test_existing_annotation_modes_reject_classification_ids(labels, mode):
    client, _ = labels
    dataset = make_dataset(client, mode)
    image = upload(client, dataset['id'], [('image.png', png())])['images'][0]
    assert save_label(client, dataset['id'], image['id'], class_id=0, reviewed=True).status_code == 422


def test_existing_label_database_migrates_without_losing_binary_labels(labels):
    client, api = labels
    with api.db() as connection:
        connection.executescript('''CREATE TABLE label_images(
            id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, name TEXT NOT NULL,
            width INTEGER NOT NULL, height INTEGER NOT NULL, boxes TEXT NOT NULL,
            label TEXT, reviewed INTEGER NOT NULL DEFAULT 0, removed INTEGER NOT NULL DEFAULT 0);
            INSERT INTO label_images VALUES('legacy','old','old.png',80,40,'[]','normal',1,0);''')
    good(client.get('/api/labels/datasets'))
    good(client.get('/api/labels/datasets'))
    with api.db() as connection:
        row = connection.execute("SELECT * FROM label_images WHERE id='legacy'").fetchone()
        assert row['label'] == 'normal' and row['class_id'] is None and row['reviewed'] == 1


@pytest.mark.parametrize('mode', ['detection', 'classification', 'binary'])
def test_annotation_export_does_not_require_or_include_image_files(labels, mode):
    client, api = labels
    dataset = make_dataset(client, mode, ['A', 'B'])
    did = dataset['id']
    image = upload(client, did, [('nested/original name.jpg', png())])['images'][0]
    annotation = {'reviewed': True}
    if mode == 'classification':
        annotation['class_id'] = 1
    if mode == 'binary':
        annotation['label'] = 'anomaly'
    good(save_label(client, did, image['id'], **annotation))
    (api.ROOT / 'labeling' / did / f'{image["id"]}.png').unlink()
    response = client.get(f'/api/labels/datasets/{did}/export')
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert not any(name.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff')) for name in archive.namelist())
        manifest = json.loads(archive.read('manifest.json'))
        assert manifest['includes_images'] is False
        assert manifest['images'][0]['original_name'] == 'nested/original name.jpg'
        if mode == 'detection':
            assert archive.read('labels/nested/original name.txt') == b''


@pytest.mark.parametrize('mode', ['detection', 'classification', 'binary'])
def test_ambiguous_original_image_names_are_not_silently_overwritten(labels, mode):
    client, _ = labels
    dataset = make_dataset(client, mode, ['A'])
    did = dataset['id']
    names = ['same.jpg', 'same.png'] if mode == 'detection' else ['same.png', 'same.png']
    images = upload(client, did, [(name, png()) for name in names])['images']
    for image in images:
        annotation = {'reviewed': True}
        if mode == 'classification': annotation['class_id'] = 0
        if mode == 'binary': annotation['label'] = 'normal'
        good(save_label(client, did, image['id'], **annotation))
    assert client.get(f'/api/labels/datasets/{did}/export').status_code == 409
