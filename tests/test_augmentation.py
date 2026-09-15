"""Training-only augmentation preserves labels and validation samples."""

import cv2
import numpy as np
import pytest

from test_lifecycle import workspace

from backend.contracts import Node, NodeData, Edge, template, validate_flow
from backend.training_data import prepare_dataset


def augmented_flow(method, mode='train', before='train_classifier'):
    flow = template(method, False, mode, crop=True) if before == 'crop' else template(method, False, mode)
    target = next(n for n in flow.nodes if n.data.kind == before)
    edge = next(e for e in flow.edges if e.target == target.id)
    aug = Node(id='augment', data=NodeData(kind='augment_flip'))
    edge.target = aug.id
    flow.nodes.append(aug)
    flow.edges.append(Edge(id='aug-out', source=aug.id, target=target.id))
    return flow


@pytest.mark.parametrize('method', ['classifier', 'detector'])
def test_augmentation_is_optional_and_training_only(method):
    from backend.lifecycle import inference_recipe
    from backend.contracts import Project
    flow = augmented_flow(method, before='train_' + method)
    assert 'augment_flip' in [n.data.kind for n in validate_flow(flow)]
    recipe = inference_recipe(Project(method=method, mode='train', workflow=flow), method, {'size': 64})
    assert not any(n.data.kind.startswith('augment_') for n in recipe.workflow.nodes)
    bad = augmented_flow(method, 'inference', before=method)
    with pytest.raises(ValueError, match='擴增'):
        validate_flow(bad)


@pytest.mark.parametrize('before', ['crop', 'preprocess', 'validation'])
def test_reject_misplaced_augmentation(before):
    with pytest.raises(ValueError, match='擴增'):
        validate_flow(augmented_flow('classifier', before=before))


def test_patchcore_rejects_augmentation():
    with pytest.raises(ValueError, match='擴增'):
        validate_flow(augmented_flow('patchcore', before='train_patchcore'))


@pytest.mark.parametrize('kind, options, expected', [
    ('augment_flip', {'flip_axis': 'horizontal'}, (.6, .2, .3, .4)),
    ('augment_flip', {'flip_axis': 'vertical'}, (.1, .4, .3, .4)),
    ('augment_rotate', {'rotation_angle': 90}, (.4, .1, .4, .3)),
    ('augment_rotate', {'rotation_angle': 180}, (.6, .4, .3, .4)),
    ('augment_rotate', {'rotation_angle': 270}, (.2, .6, .4, .3)),
])
def test_geometry_transforms_pixels_and_boxes_together(kind, options, expected):
    from backend.augmentation import augment_image
    image = np.zeros((20, 30, 3), np.uint8)
    image[4:12, 3:12] = 255
    box = {'label': 'part', 'x': .1, 'y': .2, 'w': .3, 'h': .4}
    output, boxes = augment_image(image, [box], [NodeData(kind=kind, **options).model_dump()], np.random.default_rng(1))
    assert tuple(boxes[0][key] for key in ('x', 'y', 'w', 'h')) == pytest.approx(expected)
    h, w = output.shape[:2]
    ys, xs = np.where(output[:, :, 0] > 0)
    actual = (xs.min()/w, ys.min()/h, (xs.max()-xs.min()+1)/w, (ys.max()-ys.min()+1)/h)
    assert actual == pytest.approx(expected)
    assert box['x'] == .1


@pytest.mark.parametrize('method', ['classifier', 'detector'])
def test_prepared_dataset_augments_train_only_and_is_reproducible(tmp_path, method):
    rng = np.random.default_rng(6)
    samples = []
    for i in range(4):
        image = rng.integers(0, 255, (32, 64, 3), dtype=np.uint8)
        path = tmp_path / f'{i}.png'
        cv2.imwrite(str(path), image)
        target = {'classification_label': str(i % 2)} if method == 'classifier' else {
            'boxes': [{'label': 'part', 'x': .1, 'y': .2, 'w': .3, 'h': .4}]}
        samples.append({'image_path': str(path), 'split': 'train' if i < 2 else 'validation', 'target': target})
    config = {'size': 64, 'seed': 3, 'augmentations': [NodeData(kind='augment_flip', augment_probability=1).model_dump(), NodeData(kind='augment_color', augment_probability=1).model_dump()]}
    plain = prepare_dataset(method, samples, tmp_path / 'plain', {'size': 64})
    result = prepare_dataset(method, samples, tmp_path / 'aug', config)
    repeat = prepare_dataset(method, samples, tmp_path / 'repeat', config)
    assert result['counts']['train'] == 4
    assert result['counts']['validation'] == plain['counts']['validation'] == 2
    assert result['augmentation']['added'] == 2
    for path in (tmp_path / 'aug').rglob('*.png'):
        rel = path.relative_to(tmp_path / 'aug')
        assert path.read_bytes() == (tmp_path / 'repeat' / rel).read_bytes()
        if 'val' in rel.parts:
            assert path.read_bytes() == (tmp_path / 'plain' / rel).read_bytes()
    if method == 'detector':
        for path in (tmp_path / 'aug' / 'labels/train').glob('*aug*.txt'):
            assert list(map(float, path.read_text().split()[1:])) == pytest.approx([.75, .4, .3, .4])


def test_augmented_copy_cannot_duplicate_validation_content(tmp_path):
    rng = np.random.default_rng(17)
    first = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    images = [first, rng.integers(0, 255, first.shape, dtype=np.uint8),
              cv2.flip(first, 1), rng.integers(0, 255, first.shape, dtype=np.uint8)]
    rows = []
    for index, image in enumerate(images):
        path = tmp_path / f'{index}.png'
        cv2.imwrite(str(path), image)
        rows.append({'image_path': str(path), 'split': 'train' if index < 2 else 'validation',
                     'target': {'classification_label': str(index % 2)}})
    result = prepare_dataset('classifier', rows, tmp_path / 'dataset', {
        'size': 64, 'augmentations': [NodeData(kind='augment_flip', augment_probability=1).model_dump()]})
    assert result['augmentation']['added'] == 1
    assert result['augmentation']['skipped_duplicates'] == 1
    assert result['counts']['validation'] == 2


def test_training_request_captures_connected_augmentation(workspace, monkeypatch):
    from test_lifecycle import api, good, switch
    from backend import lifecycle
    from test_classification_datasets import upload
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'augmented training'}))['id']
    dataset = good(upload(client, pid))
    weights = api.project_dir(pid) / 'trusted-test-weights.pt'
    weights.write_bytes(b'test stub')
    switch(client, pid, 'classifier', 'train', workflow=augmented_flow('classifier').model_dump(),
           training={'dataset_id': dataset['id'], 'model_path': str(weights), 'device': 'cpu'})
    monkeypatch.setattr(lifecycle, 'execute_training', lambda *args: None)
    job = good(client.post(f'/api/projects/{pid}/train', json={'method': 'classifier'}))
    assert [op['kind'] for op in job['config']['augmentations']] == ['augment_flip']
    assert not any(n['data']['kind'].startswith('augment_') for n in job['recipe']['workflow']['nodes'])
    job.update(status='failed')
    api.put_job(job)


def test_probability_sampling_is_per_node_and_reproducible():
    from backend.augmentation import sample_operations
    ops = [{'kind':'augment_flip','augment_probability':0},
           {'kind':'augment_rotate','augment_probability':1},
           {'kind':'augment_color','augment_probability':.3}]
    def picks():
        rng = np.random.default_rng(91)
        return [[op['kind'] for op in sample_operations(ops, rng)] for _ in range(1000)]
    first = picks()
    assert first == picks()
    assert all('augment_flip' not in row and 'augment_rotate' in row for row in first)
    assert 250 < sum('augment_color' in row for row in first) < 350


def test_zero_probability_does_not_add_training_copies(tmp_path):
    from test_training_data import classifier_samples
    result = prepare_dataset('classifier', classifier_samples(tmp_path), tmp_path/'dataset', {
        'size':64, 'augmentations':[NodeData(kind='augment_flip', augment_probability=0).model_dump()]})
    assert result['counts']['train'] == 2
    assert result['augmentation']['added'] == 0
    assert result['augmentation']['skipped_probability'] == 2
