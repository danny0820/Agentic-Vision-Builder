"""Quick workflows show predictions without inventing quality criteria."""
import numpy as np
import pytest
from backend.contracts import Project, template, fingerprint
from backend.vision import run_image


@pytest.mark.parametrize('method', ['patchcore', 'pixel_compare', 'detector', 'classifier'])
def test_every_node_executes_required_upstream(method, monkeypatch):
    from backend import supervised, patchcore
    monkeypatch.setattr(supervised, 'predict', lambda *args, **kwargs: (
        {'classes': [{'name': 'OK', 'confidence': .9}]} if args[0] == 'classifier'
        else {'detections': [{'name': 'scratch', 'confidence': .9, 'bbox': [1, 2, 10, 20]}]}
    ))
    monkeypatch.setattr(patchcore, 'predict',
                        lambda image, directory, config: (np.zeros(image.shape[:2], np.float32), 0.0))
    project = Project(workflow=template(method, align=True))
    from backend.contracts import Rect
    project.template_roi = Rect(x=.1, y=.1, w=.3, h=.3)
    image = np.random.default_rng(4).integers(0, 255, (80, 120, 3), dtype=np.uint8)
    resource = {'id': 'test-bank', 'directory': 'unused', 'model_path': 'test-only.pt',
                'config': {}, 'calibrated': True}
    for index, node in enumerate(project.workflow.nodes):
        captured = []
        _, _, meta = run_image(project, image, image, target_id=node.id,
                               on_node=lambda n, preview, trace: captured.append((n.id, preview.copy() if preview is not None else None)),
                               model_resource=resource)
        expected = [n.id for n in project.workflow.nodes[:index + 1]]
        if method == 'patchcore':
            if node.data.kind == 'memory_bank':
                expected = [node.id]
            elif node.data.kind in ('patchcore', 'threshold', 'result'):
                model = next(n for n in project.workflow.nodes if n.data.kind == 'patchcore')
                expected.insert(expected.index(model.id), 'bank')
        assert [trace['id'] for trace in meta['traces']] == expected
        assert [node_id for node_id, _ in captured] == expected
        assert all(preview.size for _, preview in captured if preview is not None)
        assert [nid for nid, preview in captured if preview is None] == (['bank'] if method=='patchcore' and 'bank' in expected else [])


@pytest.mark.parametrize('method', ['classifier', 'detector'])
def test_recognition_only_preserves_model_output(method, monkeypatch):
    from backend import supervised
    monkeypatch.setattr(supervised, 'predict', lambda *args, **kwargs: (
        {'classes': [{'name': 'cat', 'confidence': .9}]} if method == 'classifier'
        else {'detections': [{'name': 'cat', 'confidence': .9, 'bbox': [1, 2, 10, 20]}]}
    ))
    project = Project(workflow=template(method))
    rule = next(n for n in project.workflow.nodes if n.data.kind.endswith('_decision'))
    before = fingerprint(project)
    rule.data.decision_enabled = False
    assert fingerprint(project) != before
    resource = {'model_path': 'test-only.pt', 'config': {}}
    _, _, meta = run_image(project, None, np.zeros((80, 120, 3), np.uint8), model_resource=resource)
    assert meta['output']['decision'] == 'UNSCORED'
    assert len(meta['traces']) == len(project.workflow.nodes)
    if method == 'classifier':
        assert meta['output']['predicted_class'] == 'cat'
        rule.data.normal_classes = ['cat']
    else:
        assert meta['output']['count'] == 1
        assert meta['output']['detections'][0]['original_bbox'] != [1, 2, 10, 20]
        rule.data.expected_count = 1
    rule.data.decision_enabled = True
    assert run_image(project, None, np.zeros((80, 120, 3), np.uint8), model_resource=resource)[2]['output']['decision'] == 'OK'
