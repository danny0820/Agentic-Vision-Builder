"""Workflow/geometry contracts independent of persistence and real model weights."""
import cv2
import numpy as np
import pytest

from backend.contracts import Edge, Project, Rect, Workflow, fingerprint, template, validate_flow
from backend.vision import NotReady, prepare_image, run_image


@pytest.mark.parametrize('method', ['classifier', 'detector'])
@pytest.mark.parametrize('mode', ['train', 'inference'])
def test_supervised_defaults_use_full_image(method, mode):
    flow = template(method, mode=mode)
    assert 'crop' not in [node.data.kind for node in validate_flow(flow)]
    project = Project(method=method, mode=mode, workflow=flow,
                      roi=Rect(x=.25, y=.25, w=.5, h=.5))
    image = np.zeros((30, 50, 3), np.uint8)
    prepared, offset = prepare_image(project, image, None)
    assert prepared.shape == image.shape
    assert offset == (0, 0)


@pytest.mark.parametrize('method', ['classifier', 'detector'])
@pytest.mark.parametrize('crop_enabled', [False, True])
def test_supervised_inference_recipe_preserves_optional_crop(method, crop_enabled):
    from backend.lifecycle import inference_recipe
    training = template(method, mode='train', crop=crop_enabled)
    project = Project(method=method, mode='train', workflow=training)
    recipe = inference_recipe(project, method, project.training.model_dump())
    assert ('crop' in [node.data.kind for node in validate_flow(recipe.workflow)]) is crop_enabled


def legacy_patchcore_flow():
    kinds = ['train_input', 'crop', 'preprocess', 'feature_extract', 'coreset',
             'memory_bank', 'validation', 'publish']
    return {'nodes': [{'id': f'old{i}', 'position': {'x': i * 270, 'y': 240},
                       'data': {'kind': kind, 'size': 128}} for i, kind in enumerate(kinds)],
            'edges': [{'id': f'edge{i}', 'source': f'old{i}', 'target': f'old{i+1}'}
                      for i in range(7)]}


def test_legacy_training_flow_migrates_without_losing_wiring_or_settings():
    raw = legacy_patchcore_flow()
    raw['nodes'].reverse()
    flow = Workflow.model_validate(raw)
    order = validate_flow(flow)
    assert [(n.id, n.data.kind) for n in order] == [
        ('old0', 'train_input'), ('old1', 'crop'), ('old2', 'preprocess'),
        ('old3', 'train_patchcore'), ('old6', 'validation'), ('old7', 'publish')]
    assert order[2].data.size == 128
    assert order[3].position == {'x': 810, 'y': 240}
    assert Workflow.model_validate(flow.model_dump()) == flow
    # Parsing must not mutate a stored historical job / imported dictionary.
    assert len(raw['nodes']) == 8


def test_legacy_migration_does_not_hide_broken_or_branched_connections():
    raw = legacy_patchcore_flow()
    raw['edges'].append({'id': 'branch', 'source': 'old4', 'target': 'old7'})
    with pytest.raises(ValueError):
        validate_flow(Workflow.model_validate(raw))


@pytest.mark.parametrize('method', ['patchcore', 'classifier', 'detector'])
@pytest.mark.parametrize('mode', ['train', 'inference'])
@pytest.mark.parametrize('align', [False, True])
def test_all_six_workflows_are_connected_typed_and_ordered(method, mode, align):
    flow = template(method, align, mode)
    expected = validate_flow(flow)
    assert len(expected) == len(flow.nodes)
    assert expected[0].data.kind == ('train_input' if mode == 'train' else 'input')
    assert expected[-1].data.kind == ('publish' if mode == 'train' else 'result')
    assert any(node.data.kind == 'align' for node in expected) is align
    flow.nodes.reverse()
    flow.edges.reverse()
    assert [node.id for node in validate_flow(flow)] == [node.id for node in expected]


@pytest.mark.parametrize('mutation', ['cycle', 'disconnected', 'duplicate_edge', 'duplicate_node', 'wrong_order', 'foreign_target'])
def test_invalid_graphs_rejected(mutation):
    flow = template('classifier', mode='train')
    if mutation == 'cycle':
        flow.edges.append(Edge(id='cycle', source=flow.nodes[-1].id, target='n0'))
    elif mutation == 'disconnected':
        flow.edges.pop()
    elif mutation == 'duplicate_edge':
        flow.edges.append(flow.edges[0])
    elif mutation == 'duplicate_node':
        flow.nodes.append(flow.nodes[0])
    elif mutation == 'wrong_order':
        flow.nodes[2].data.kind = 'publish'
    else:
        flow.edges[0].target = 'absent'
    with pytest.raises(ValueError):
        validate_flow(flow)


def test_memory_bank_is_only_required_at_patchcore_prefix():
    flow = template('patchcore')
    flow.edges = [edge for edge in flow.edges if edge.source != 'bank']
    assert [node.data.kind for node in validate_flow(flow, target_id='n1')] == ['input', 'crop']
    assert [node.data.kind for node in validate_flow(flow, target_id='bank')] == ['memory_bank']
    with pytest.raises(ValueError, match='Memory Bank'):
        validate_flow(flow)
    model_id = next(node.id for node in flow.nodes if node.data.kind == 'patchcore')
    with pytest.raises(ValueError, match='Memory Bank'):
        validate_flow(flow, target_id=model_id)


def test_missing_bank_node_cannot_create_executable_patchcore_flow():
    flow = template('patchcore')
    flow.nodes = [node for node in flow.nodes if node.id != 'bank']
    flow.edges = [edge for edge in flow.edges if edge.source != 'bank']
    assert len(validate_flow(flow, target_id='n1')) == 2
    with pytest.raises(ValueError, match='Memory Bank|記憶庫'):
        validate_flow(flow, executable=True)


@pytest.mark.parametrize('mutation', ['wrong_port', 'wrong_target', 'incoming_bank', 'duplicate_bank_edge', 'image_memory_port'])
def test_memory_ports_reject_incompatible_connections(mutation):
    flow = template('patchcore')
    link = next(edge for edge in flow.edges if edge.source == 'bank')
    if mutation == 'wrong_port':
        link.targetHandle = 'image'
    elif mutation == 'wrong_target':
        link.target = 'n1'
    elif mutation == 'incoming_bank':
        flow.edges.append(Edge(id='bad', source='n0', target='bank'))
    elif mutation == 'duplicate_bank_edge':
        flow.edges.append(link)
    else:
        flow.edges[0].targetHandle = 'memory'
    with pytest.raises(ValueError):
        validate_flow(flow)


def test_partial_preview_does_not_require_downstream_or_model():
    flow = template('patchcore')
    result = next(node.id for node in flow.nodes if node.data.kind == 'result')
    next(edge for edge in flow.edges if edge.target == result).target = 'missing'
    project = Project(workflow=flow, roi=Rect(x=.25, y=.25, w=.5, h=.5))
    image = np.arange(80 * 120 * 3, dtype=np.uint8).reshape(80, 120, 3)
    _, preview, output = run_image(project, None, image, target_id='n1')
    np.testing.assert_array_equal(preview, image[20:60, 30:90])
    assert [trace['kind'] for trace in output['traces']] == ['input', 'crop']
    with pytest.raises(ValueError):
        validate_flow(flow)


def test_fingerprint_separates_feature_recipe_from_decision_and_layout():
    project = Project(workflow=template('patchcore'))
    original = fingerprint(project, model_signature='weights-v1')
    project.threshold = 5
    project.pixel_threshold = 3
    project.min_area = 999
    project.workflow.nodes[0].position = {'x': 900, 'y': 800}
    assert fingerprint(project, model_signature='weights-v1') == original
    assert fingerprint(project, model_signature='weights-v2') != original
    next(node for node in project.workflow.nodes if node.data.kind == 'preprocess').data.size = 512
    assert fingerprint(project, model_signature='weights-v1') != original


def test_patchcore_raw_image_score_decides_ng_even_without_visible_region(monkeypatch):
    from backend import patchcore
    image = np.zeros((100, 200, 3), np.uint8)
    project = Project(workflow=template('patchcore'), roi=Rect(x=.25, y=.2, w=.5, h=.6),
                      threshold=2, pixel_threshold=5, min_area=30)
    received = []

    def predict(roi, directory, config):
        received.append(roi.shape)
        return np.full(roi.shape[:2], 0.5, np.float32), 3.0

    monkeypatch.setattr(patchcore, 'predict', predict)
    resource = {'id': 'bank1', 'directory': 'unused', 'config': {}, 'calibrated': True}
    score, roi, result = run_image(project, None, image, model_resource=resource)
    assert received == [(60, 100, 3)] and score.shape == (60, 100)
    assert roi.shape == (60, 100, 3)
    assert result['output']['decision'] == 'NG'
    assert result['output']['regions'] == []
    assert result['output']['image_score'] == 3.0
    project.threshold = 3.0
    assert run_image(project, None, image, model_resource=resource)[2]['output']['decision'] == 'OK'
    resource['calibrated'] = False
    assert run_image(project, None, image, model_resource=resource)[2]['output']['decision'] == 'UNSCORED'


def test_training_geometry_matches_inference_edges_and_native_roi():
    golden = np.random.default_rng(4).integers(0, 255, (100, 150, 3), np.uint8)
    image = cv2.warpAffine(golden, np.float32([[1, 0, 7], [0, 1, 4]]), (150, 100))
    project = Project(workflow=template('patchcore', True, 'train'),
                      roi=Rect(x=.2, y=.2, w=.4, h=.4),
                      template_roi=Rect(x=.15, y=.15, w=.2, h=.2))
    expected = golden[20:60, 30:90]
    project.workflow.nodes.reverse()
    actual, offset = prepare_image(project, image, golden)
    np.testing.assert_array_equal(actual, expected)
    assert offset == (37, 24)


def test_model_resource_required_and_wrong_modes_cannot_infer():
    image = np.zeros((64, 64, 3), np.uint8)
    for method in ('patchcore', 'classifier', 'detector'):
        with pytest.raises(NotReady):
            run_image(Project(workflow=template(method)), None, image)
        with pytest.raises(ValueError, match='訓練'):
            run_image(Project(workflow=template(method, mode='train')), None, image)


def test_incomplete_inference_draft_is_not_rewired():
    from backend.contracts import Workspace, align_supervised_inference_drafts
    flow = template('classifier', crop=True)
    flow.nodes = flow.nodes[:2]
    flow.edges = flow.edges[:1]
    original = flow.model_dump()
    project = Project(workspaces={
        'classifier:train': Workspace(workflow=template('classifier', mode='train')),
        'classifier:inference': Workspace(workflow=flow),
    })
    align_supervised_inference_drafts(project)
    assert project.workspaces['classifier:inference'].workflow.model_dump() == original
