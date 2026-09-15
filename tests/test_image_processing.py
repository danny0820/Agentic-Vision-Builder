"""Deterministic image recipes, without pretrained models or accuracy claims."""
import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from backend.contracts import (
    Edge, Node, NodeData, Project, Rect, Workflow, fingerprint, template,
    validate_flow,
)
from backend.lifecycle import inference_recipe
from backend.vision import prepare_image, run_image
from test_lifecycle import workspace, numerical_patchcore, api, good, wait_job, switch


def insert_before(flow, target_kind, processors):
    """Wire custom data into a real template without depending on array order."""
    target = next(node for node in flow.nodes if node.data.kind == target_kind)
    incoming = next(edge for edge in flow.edges if edge.target == target.id)
    previous = incoming.source
    flow.edges.remove(incoming)
    for index, data in enumerate(processors):
        node = Node(id=f'processing-{index}', data=NodeData(**data))
        flow.nodes.append(node)
        flow.edges.append(Edge(id=f'processing-edge-{index}', source=previous, target=node.id))
        previous = node.id
    flow.edges.append(Edge(id='processing-end', source=previous, target=target.id))
    return flow


@pytest.mark.parametrize('method,mode', [
    ('patchcore', 'train'), ('classifier', 'train'), ('detector', 'train'),
    ('patchcore', 'inference'), ('classifier', 'inference'),
    ('detector', 'inference'), ('pixel_compare', 'inference'),
])
@pytest.mark.parametrize('alignment', [False, True])
def test_processors_extend_each_method_in_connected_order(method, mode, alignment):
    flow = insert_before(template(method, alignment, mode),
                         'pixel_compare' if method == 'pixel_compare' else 'preprocess',
                         [{'kind': 'image_adjust'}, {'kind': 'denoise'},
                          {'kind': 'grayscale'}, {'kind': 'clahe'},
                          {'kind': 'image_adjust', 'brightness': -10}])
    flow.nodes.reverse()
    flow.edges.reverse()
    order = validate_flow(flow)
    processors = [node.data.kind for node in order if node.id.startswith('processing-')]
    assert processors == ['image_adjust', 'denoise', 'grayscale', 'clahe', 'image_adjust']
    assert [node.data.kind for node in validate_flow(flow, target_id='processing-2')][-3:] == [
        'image_adjust', 'denoise', 'grayscale']


@pytest.mark.parametrize('kind,field,value', [
    ('image_adjust', 'brightness', -101), ('image_adjust', 'brightness', 101),
    ('image_adjust', 'brightness', 1.5), ('image_adjust', 'contrast', .09),
    ('image_adjust', 'contrast', 3.01), ('image_adjust', 'contrast', float('nan')),
    ('denoise', 'blur_kernel', 0), ('denoise', 'blur_kernel', 16),
    ('denoise', 'blur_kernel', 4), ('clahe', 'clip_limit', 0),
    ('clahe', 'clip_limit', 11), ('clahe', 'tile_grid_size', 1),
    ('clahe', 'tile_grid_size', 17),
])
def test_processing_parameters_reject_unsafe_or_ambiguous_values(kind, field, value):
    with pytest.raises(ValidationError) as error:
        NodeData(kind=kind, **{field: value})
    assert error.value.errors()[0]['loc'] == (field,)


@pytest.mark.parametrize('target_kind,alignment', [
    ('input', False), ('align', True), ('crop', False),
    ('classifier', False), ('classification_decision', False), ('result', False),
])
def test_processing_cannot_precede_geometry_or_follow_model_preprocessing(target_kind, alignment):
    flow = template('classifier', alignment, crop=target_kind == 'crop')
    if target_kind == 'input':
        processor = Node(id='first', data=NodeData(kind='grayscale'))
        flow.nodes.append(processor)
        flow.edges.append(Edge(id='first-edge', source=processor.id, target='n0'))
    else:
        insert_before(flow, target_kind, [{'kind': 'grayscale'}])
    with pytest.raises(ValueError):
        validate_flow(flow)


def test_processing_without_roi_preserves_full_image_dimensions():
    flow = Workflow(nodes=[
        Node(id='input', data=NodeData(kind='input')),
        Node(id='gray', data=NodeData(kind='grayscale')),
    ], edges=[Edge(id='image-gray', source='input', target='gray')])
    image = np.full((23, 41, 3), (0, 0, 255), np.uint8)
    _, output, context = run_image(Project(workflow=flow), None, image, target_id='gray')
    assert output.shape == (23, 41, 3) and output.dtype == np.uint8
    assert np.all(output == 76)
    assert context['offset'] == [0, 0]


@pytest.mark.parametrize('data', [
    {'kind': 'image_adjust', 'contrast': 1.5, 'brightness': -20},
    {'kind': 'denoise', 'blur_kernel': 3},
    {'kind': 'grayscale'},
    {'kind': 'clahe', 'clip_limit': 3, 'tile_grid_size': 4},
])
def test_real_processing_outputs_and_training_previews_match_inference(data):
    image = np.random.default_rng(31).integers(0, 256, (32, 48, 3), dtype=np.uint8)
    roi = image[8:24, 12:36]
    if data['kind'] == 'image_adjust':
        expected = np.clip(np.rint(roi.astype(np.float64) * 1.5 - 20), 0, 255).astype(np.uint8)
    elif data['kind'] == 'denoise':
        expected = cv2.GaussianBlur(roi, (3, 3), 0)
    elif data['kind'] == 'grayscale':
        expected = np.repeat(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)[:, :, None], 3, axis=2)
    else:
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=3, tileGridSize=(4, 4)).apply(lab[:, :, 0])
        expected = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    project = Project(method='classifier', mode='train',
                      workflow=insert_before(template('classifier', mode='train', crop=True), 'preprocess', [data]),
                      roi=Rect(x=.25, y=.25, w=.5, h=.5))
    previews = {}
    prepared, offset = prepare_image(project, image, on_node=lambda node, preview, trace:
                                    previews.update({node.data.kind: preview.copy()}))
    np.testing.assert_array_equal(prepared, expected)
    np.testing.assert_array_equal(previews[data['kind']], expected)
    np.testing.assert_array_equal(previews['preprocess'], cv2.resize(expected, (224, 224)))
    assert prepared.dtype == np.uint8 and offset == (12, 8)
    _, preview, result = run_image(project, None, image, target_id='processing-0')
    np.testing.assert_array_equal(preview, expected)
    assert result['traces'][-1]['output_type'] == 'image'
    assert result['offset'] == [12, 8]


def test_pixel_comparison_processes_reference_with_identical_order_and_settings():
    flow = insert_before(template('pixel_compare'), 'pixel_compare', [
        {'kind': 'image_adjust', 'contrast': 2, 'brightness': -20}, {'kind': 'grayscale'},
    ])
    image = np.full((16, 24, 3), (30, 60, 90), np.uint8)
    reference = np.full((16, 24, 3), (40, 70, 100), np.uint8)
    score, output, _ = run_image(Project(method='pixel_compare', workflow=flow), reference, image)
    assert np.all(output == 111)
    np.testing.assert_allclose(score, 20 / 255)
    score, _, _ = run_image(Project(method='pixel_compare', workflow=flow), image, image)
    assert not np.any(score)


@pytest.mark.parametrize('method', ['patchcore', 'classifier', 'detector'])
def test_frozen_inference_recipe_preserves_repeated_processing_and_invalidates_on_change(method):
    flow = insert_before(template(method, mode='train'), 'preprocess', [
        {'kind': 'image_adjust', 'brightness': 20}, {'kind': 'denoise', 'blur_kernel': 5},
        {'kind': 'image_adjust', 'brightness': -10},
    ])
    flow.nodes.reverse()
    project = Project(method=method, mode='train', workflow=flow)
    frozen = inference_recipe(project, method, project.training.model_dump())
    processors = [node for node in validate_flow(frozen.workflow) if node.id.startswith('processing-')]
    assert [(node.data.kind, node.data.brightness, node.data.blur_kernel) for node in processors] == [
        ('image_adjust', 20, 3), ('denoise', 0, 5), ('image_adjust', -10, 3)]
    original = fingerprint(frozen)
    next(node for node in project.workflow.nodes if node.id == 'processing-0').data.brightness = 25
    assert fingerprint(inference_recipe(project, method, project.training.model_dump())) != original
    assert fingerprint(frozen) == original
    image = np.full((64, 96, 3), 50, np.uint8)
    _, output, _ = run_image(frozen, None, image, target_id=processors[-1].id)
    assert np.all(output == 60)


def test_freezing_recipe_avoids_generated_node_and_edge_id_collisions():
    flow = insert_before(template('classifier', mode='train', crop=True), 'preprocess', [
        {'kind': 'image_adjust', 'brightness': 20}, {'kind': 'grayscale'},
    ])
    replacements = {'n3': 'train-model', 'processing-0': 'n3'}
    for node in flow.nodes:
        node.id = replacements.get(node.id, node.id)
    for edge in flow.edges:
        edge.source = replacements.get(edge.source, edge.source)
        edge.target = replacements.get(edge.target, edge.target)
    project = Project(method='classifier', mode='train', workflow=flow)
    frozen = inference_recipe(project, 'classifier', project.training.model_dump())
    assert len({node.id for node in frozen.workflow.nodes}) == len(frozen.workflow.nodes)
    assert len({edge.id for edge in frozen.workflow.edges}) == len(frozen.workflow.edges)
    assert [node.data.kind for node in validate_flow(frozen.workflow)] == [
        'input', 'crop', 'image_adjust', 'grayscale', 'preprocess',
        'classifier', 'classification_decision', 'result']


def test_frozen_processing_recipe_layout_follows_edges_without_moving_training_nodes():
    flow = insert_before(template('patchcore', True, 'train'), 'preprocess', [
        {'kind': 'image_adjust'}, {'kind': 'clahe'},
    ])
    flow.nodes.reverse()
    original = flow.model_dump()
    project = Project(mode='train', workflow=flow)
    frozen = inference_recipe(project, 'patchcore', project.training.model_dump())
    order = validate_flow(frozen.workflow)
    image_nodes = [node for node in order if node.data.kind != 'memory_bank']
    assert [node.position for node in image_nodes] == [
        {'x': 60 + 270 * index, 'y': 240} for index in range(len(image_nodes))]
    bank = next(node for node in order if node.data.kind == 'memory_bank')
    model = next(node for node in order if node.data.kind == 'patchcore')
    assert bank.position == {'x': model.position['x'] - 270, 'y': 20}
    assert flow.model_dump() == original


def test_legacy_training_migration_retains_processing_before_model_chain():
    kinds = ['train_input', 'grayscale', 'preprocess', 'feature_extract',
             'coreset', 'memory_bank', 'validation', 'publish']
    flow = Workflow.model_validate({
        'nodes': [{'id': str(index), 'data': {'kind': kind}}
                  for index, kind in enumerate(kinds)],
        'edges': [{'id': str(index), 'source': str(index), 'target': str(index+1)}
                  for index in range(len(kinds)-1)],
    })
    assert [node.data.kind for node in validate_flow(flow)] == [
        'train_input', 'grayscale', 'preprocess', 'train_patchcore', 'validation', 'publish']
    project = Project(mode='train', workflow=flow)
    frozen = inference_recipe(project, 'patchcore', project.training.model_dump())
    assert [node.data.kind for node in validate_flow(frozen.workflow)] == [
        'input', 'grayscale', 'preprocess', 'memory_bank', 'patchcore', 'threshold', 'result']


def test_processing_survives_training_artifact_calibration_and_version(numerical_patchcore):
    state = numerical_patchcore()
    flow = insert_before(template('patchcore', mode='train'), 'preprocess', [
        {'kind': 'image_adjust', 'brightness': 20}, {'kind': 'grayscale'},
    ])
    switch(state.client, state.pid, 'patchcore', 'train', workflow=flow.model_dump())
    trained = wait_job(state.client, state.client.post(f'/api/projects/{state.pid}/train',
                                                     json={'method': 'patchcore'}))
    assert trained['status'] == 'completed', trained
    artifacts = good(state.client.get(f'/api/projects/{state.pid}/artifacts'))
    artifact = next(item for item in artifacts if item['id'] == trained['artifact_id'])
    bank = np.load(api.project_dir(state.pid) / trained['id'] / 'artifact' / 'memory_bank.npy')
    for index, source in enumerate(trained['sources']):
        original = cv2.imread(str(api.project_dir(state.pid) / f'{source["id"]}.png'))
        expected = cv2.cvtColor(original[8:56, 12:84] + 20, cv2.COLOR_BGR2GRAY)
        assert bank[index] == pytest.approx(float(expected.mean()))
    calibration = wait_job(state.client, state.client.post(
        f'/api/projects/{state.pid}/calibration-runs', json={'artifact_id': artifact['id']}))
    assert calibration['status'] == 'completed'
    assert all(not row.get('error') for row in calibration['results'])
    assert {'image_adjust', 'grayscale'}.issubset({row['kind'] for row in calibration['node_outputs']})
    good(state.client.post(f'/api/jobs/{calibration["id"]}/calibrate', json=state.rules))
    version = good(state.client.post(f'/api/projects/{state.pid}/versions', json={
        'artifact_id': artifact['id'], 'name': 'processed', 'calibration_job_id': calibration['id'],
    }))
    assert [node['data']['kind'] for node in version['recipe']['workflow']['nodes']
            if node['id'].startswith('processing-')] == ['image_adjust', 'grayscale']
    good(state.client.post(f'/api/projects/{state.pid}/versions/{version["id"]}/activate'))
    switch(state.client, state.pid, 'patchcore', 'inference')
    tested = wait_job(state.client, state.client.post(f'/api/projects/{state.pid}/run', json={'split': 'test'}))
    assert tested['status'] == 'completed' and tested['version_id'] == version['id']
    assert all(not row.get('error') for row in tested['results'])


@pytest.mark.parametrize('mode', ['train', 'inference'])
def test_processing_run_until_api_requires_no_model_and_saves_real_image(workspace, mode):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'processing preview'}))['id']
    image_id = api.add_image(pid, 'red.png', np.full((32, 48, 3), (0, 0, 255), np.uint8))
    project = good(client.get(f'/api/projects/{pid}'))
    project.update(method='classifier', mode=mode,
                   workflow=insert_before(template('classifier', mode=mode), 'preprocess',
                                          [{'kind': 'grayscale'}]).model_dump())
    good(client.put(f'/api/projects/{pid}', json=project))
    job = wait_job(client, client.post(f'/api/projects/{pid}/run', json={
        'target_id': 'processing-0', 'image_id': image_id,
    }))
    assert job['status'] == 'completed' and not job['results'][0].get('error')
    output = job['node_outputs'][-1]
    assert output['kind'] == 'grayscale' and output['shape'] == [32, 48]
    response = client.get(output['url'])
    assert response.status_code == 200
    preview = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert np.all(preview == 76)
