"""Reference dependency contracts and annotation export, without claiming model accuracy."""
import io
import json
import zipfile
import numpy as np
import pytest
from backend.contracts import Project, Rect, Edge, template, validate_flow, Box
from backend.vision import run_image
from test_inspection import client, new_demo


def test_reference_source_is_independently_executable():
    p = Project(workflow=template('dinov3'), roi=Rect(x=.1, y=.2, w=.5, h=.4))
    golden = np.random.default_rng(4).integers(0, 255, (80, 120, 3), dtype=np.uint8)
    score, preview, meta = run_image(p, golden, np.zeros_like(golden), target_id='reference')
    assert score is None
    np.testing.assert_array_equal(preview, golden[16:48, 12:72])
    assert [t['kind'] for t in meta['traces']] == ['reference']
    assert meta['traces'][0]['output_type'] == 'reference_image'


def test_reference_dependency_is_required_only_for_model_prefix():
    flow = template('dinov3')
    flow.edges = [e for e in flow.edges if e.source != 'reference']
    assert [n.data.kind for n in validate_flow(flow, target_id='n1')] == ['input', 'crop']
    with pytest.raises(ValueError, match='正常參考圖必須連接'):
        validate_flow(flow)
    with pytest.raises(ValueError, match='正常參考圖必須連接'):
        validate_flow(flow, target_id='n2')


def test_wrong_reference_port_and_cycle_rejected():
    flow = template('dinov3')
    flow.edges[0].targetHandle = 'reference'
    with pytest.raises(ValueError, match='正常參考輸入'):
        validate_flow(flow)
    flow = template('dinov3')
    flow.edges.append(Edge(id='bad', source='n0', target='reference'))
    with pytest.raises(ValueError, match='來源節點'):
        validate_flow(flow)
    flow = template('pixel_compare')
    flow.edges[0].targetHandle = 'reference'
    with pytest.raises(ValueError, match='正常參考輸入'):
        validate_flow(flow)


def test_reference_preview_api_does_not_need_query_image():
    p = new_demo()
    p['workflow'] = template('dinov3').model_dump()
    assert client.put('/api/projects/' + p['id'], json=p).status_code == 200
    response = client.post('/api/projects/' + p['id'] + '/run', json={'target_id':'reference'})
    assert response.status_code == 200, response.text
    import time
    for _ in range(200):
        job = client.get('/api/jobs/' + response.json()['id']).json()
        if job['status'] not in ('queued','running'): break
        time.sleep(.01)
    assert job['status'] == 'completed'
    assert [n['kind'] for n in job['node_outputs']] == ['reference']
    assert job['node_outputs'][0]['image_id'] == p['golden_id']


def test_edited_annotation_roundtrip_and_yolo_coordinates():
    p = new_demo(); pid = p['id']; image = p['images'][2]
    ann = {**image['annotation'], 'label':'NG', 'split':'train', 'boxes':[{'label':'刮痕', 'x':.2, 'y':.3, 'w':.1, 'h':.2}]}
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
        ann = {'label': label, 'split': 'train', 'group': '', 'boxes': []}
        assert client.put(f'/api/projects/{pid}/images/{iid}', json=ann).status_code == 200
        current = client.get(f'/api/projects/{pid}').json()
        assert current['images'][0]['annotation'] == ann
        assert current['workflow'] == before['workflow']
        assert current['golden_id'] is None
        with zipfile.ZipFile(io.BytesIO(client.get(f'/api/projects/{pid}/export').content)) as archive:
            assert json.loads(archive.read('dataset.json'))[0]['annotation'] == ann
            label_file = f'yolo/labels/train/{iid}.txt'
            assert (label_file in archive.namelist()) == (label == 'OK')
            if label == 'OK':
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
