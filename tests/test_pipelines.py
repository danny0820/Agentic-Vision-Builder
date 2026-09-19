"""Hand-assembled graph and frame transaction regressions; no model accuracy claim."""
import copy
import threading

import numpy as np
import pytest

from backend.pipeline_runtime import PipelineExecutor, validate_graph
from test_lifecycle import api, good, workspace


def flow(*kinds):
    nodes = [{'id': f'n{i}', 'position': {'x': i * 250, 'y': 0},
              'data': {'kind': kind, 'params': {}}} for i, kind in enumerate(kinds)]
    return {'nodes': nodes, 'edges': [{'id': f'e{i}', 'source': f'n{i}', 'target': f'n{i+1}'}
                                   for i in range(len(nodes)-1)]}


def test_graph_requires_connected_order_and_crop_before_object_classification():
    graph = flow('input', 'detector', 'tracker', 'object_crop', 'preprocess', 'classifier', 'custom_logic', 'result')
    assert len(validate_graph(graph)) == 8
    graph['edges'].append({'id': 'branch', 'source': 'n1', 'target': 'n5'})
    with pytest.raises(ValueError, match='線性'):
        validate_graph(graph)
    with pytest.raises(ValueError, match='裁切'):
        validate_graph(flow('input', 'detector', 'classifier', 'result'))
    with pytest.raises(ValueError, match='偵測'):
        validate_graph(flow('input', 'tracker', 'result'))
    with pytest.raises(ValueError, match='裁切'):
        validate_graph(flow('input', 'detector', 'preprocess', 'object_crop', 'classifier', 'result'))


def test_tracking_crops_and_per_node_models_preserve_original_identity(monkeypatch):
    graph = flow('input', 'detector', 'tracker', 'object_crop', 'preprocess', 'classifier', 'result')
    graph['nodes'][4]['data']['params'] = {'size': 24}
    calls = []

    def predict(kind, image, size, model_path=None, device='cpu', iou=.7):
        calls.append((kind, image.shape, size, model_path))
        if kind == 'detector':
            return {'detections': [{'bbox': [10, 15, 30, 35], 'name': 'product', 'confidence': .9},
                                   {'bbox': [50, 5, 90, 35], 'name': 'product', 'confidence': .8}]}
        return {'classes': [{'name': 'apple', 'confidence': .8}, {'name': 'pear', 'confidence': .2}]}

    monkeypatch.setattr('backend.supervised.predict', predict)
    resources = {'n1': {'model_path': '/detector.pt', 'config': {'size': 96}},
                 'n5': {'model_path': '/classifier.pt', 'config': {'size': 24}}}
    executor = PipelineExecutor(graph, resources, session_id='s', run_epoch='e')
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    first = executor.process(image, 1, 1., 'fixture')
    second = executor.process(image, 2, 2., 'fixture')
    assert [o['track_id'] for o in first['objects']] == [o['track_id'] for o in second['objects']]
    assert len(first['objects']) == 2
    assert first['objects'][0]['bbox'] == [10., 15., 30., 35.]
    assert first['objects'][1]['classification']['label'] == 'apple'
    assert all(o['observed'] for o in first['objects'])
    assert calls[:3] == [('detector', (50, 100, 3), 96, '/detector.pt'),
                         ('classifier', (24, 24, 3), 24, '/classifier.pt'),
                         ('classifier', (24, 24, 3), 24, '/classifier.pt')]


def test_three_distinct_crops_keep_classes_tracks_and_custom_decisions_aligned(monkeypatch):
    from backend.custom_nodes import validate_definition
    from backend.custom_runner import CustomRunner, runner_status
    if not runner_status()['ready']:
        pytest.skip('Actual custom runner unavailable')
    graph = flow('input', 'detector', 'tracker', 'object_crop', 'preprocess', 'classifier', 'custom_logic', 'result')
    graph['nodes'][4]['data']['params'] = {'size': 16}
    graph['nodes'][6]['data']['definition_snapshot'] = validate_definition({
        'name': 'handwritten confidence rule', 'code': '''def run(payload, state, params):
    objects = []
    for source in payload["objects"]:
        item = dict(source)
        classified = item["classification"]
        item["decision_label"] = classified["label"] if classified["confidence"] >= 0.8 else "UNKNOWN"
        objects.append(item)
    return {"outputs": {"objects": objects}, "state": state, "events": [], "metrics": {}}
'''})
    image = np.zeros((30, 75, 3), dtype=np.uint8)
    image[:, :20] = (0, 0, 200)
    image[:, 25:45] = (0, 180, 0)
    image[:, 55:] = (160, 0, 0)

    def predict(kind, crop, size, model_path=None, device='cpu', iou=.7):
        if kind == 'detector':
            return {'detections': [{'bbox': box, 'name': 'product', 'confidence': .99} for box in
                                   [[-5, -2, 20, 30], [25, 0, 45, 30], [55, 0, 90, 40]]]}
        assert crop.shape == (16, 16, 3)
        channel = int(crop.mean(axis=(0, 1)).argmax())
        name, confidence = [('blue', .55), ('green', .85), ('red', .95)][channel]
        return {'classes': [{'name': label, 'confidence': confidence if label == name else (1-confidence)/2}
                            for label in ('red', 'green', 'blue')]}

    monkeypatch.setattr('backend.supervised.predict', predict)
    resources = {'n1': {'model_path': '/d.pt', 'config': {'size': 75}},
                 'n5': {'model_path': '/c.pt', 'config': {'size': 16}}}
    with CustomRunner() as runner:
        result = PipelineExecutor(graph, resources, runner=runner).process(image, 1, 0., 'fixture')
    objects = result['objects']
    assert [item['object_id'] for item in objects] == ['1:0', '1:1', '1:2']
    assert [item['track_id'] for item in objects] == ['1', '2', '3']
    assert [item['bbox'] for item in objects] == [[0., 0., 20., 30.], [25., 0., 45., 30.], [55., 0., 75., 30.]]
    assert [(item['classification']['label'], item['classification']['confidence']) for item in objects] == [
        ('red', .95), ('green', .85), ('blue', .55)]
    assert [item['decision_label'] for item in objects] == ['red', 'green', 'UNKNOWN']
    assert result['outputs']['n5']['objects'][2]['classification']['label'] == 'blue'


class LogicRunner:
    def __init__(self):
        self.fail = False
        self.calls = []

    def run(self, definition, payload, state, params):
        self.calls.append((copy.deepcopy(payload), copy.deepcopy(state), copy.deepcopy(params)))
        if self.fail:
            raise ValueError('bad custom output')
        count = state.get('count', 0) + 1
        return {'outputs': {'line': params.get('line')}, 'state': {'count': count},
                'events': [{'kind': 'seen'}], 'metrics': {'count': count}}

    def close(self):
        pass


def test_frame_failure_rolls_back_custom_state_and_duplicate_is_idempotent():
    graph = flow('input', 'custom_logic', 'custom_logic', 'result')
    for node in graph['nodes'][1:3]:
        node['data']['definition_snapshot'] = {'initial_state': {}}
        node['data']['params'] = {'line': {'x1': .1, 'y1': .2, 'x2': .8, 'y2': .9}}
        node['data']['definition_snapshot']['params_schema'] = {'type': 'object', 'properties': {'line': {'type': 'line'}}}
    runner = LogicRunner()
    executor = PipelineExecutor(graph, {}, runner=runner, session_id='s', run_epoch='e')
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    first = executor.process(image, 1, 1., 'fixture')
    assert first['metrics']['n1']['count'] == 1
    assert runner.calls[0][2]['line'] == {'x1': 10., 'y1': 10., 'x2': 80., 'y2': 45.}
    assert executor.process(image, 1, 1., 'fixture') == first
    assert len(runner.calls) == 2
    runner.fail = True
    with pytest.raises(ValueError, match='bad custom'):
        executor.process(image, 2, 2., 'fixture')
    assert executor.last_result == first
    runner.fail = False
    recovered = executor.process(image, 2, 2., 'fixture')
    assert recovered['metrics']['n1']['count'] == 2
    assert len(recovered['events']) == 2
    assert all(event['frame_id'] == 2 for event in recovered['events'])


def test_later_node_failure_does_not_commit_earlier_node_updates():
    graph = flow('input', 'custom_logic', 'custom_logic', 'result')
    for node in graph['nodes'][1:3]:
        node['data']['definition_snapshot'] = {'name': node['id'], 'initial_state': {}}

    class FailLater(LogicRunner):
        def run(self, definition, payload, state, params):
            if definition['name'] == 'n2' and payload['frame']['frame_id'] == 2:
                raise ValueError('downstream failure')
            return super().run(definition, payload, state, params)

    runner = FailLater()
    executor = PipelineExecutor(graph, {}, runner=runner)
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    first = executor.process(image, 1, 1., 'fixture')
    with pytest.raises(ValueError, match='downstream'):
        executor.process(image, 2, 2., 'fixture')
    assert executor.states == {'n1': {'count': 1}, 'n2': {'count': 1}}
    assert executor.last_result == first
    after = executor.process(image, 3, 3., 'fixture')
    assert after['metrics'] == {'n1': {'count': 2}, 'n2': {'count': 2}}


def test_stop_during_first_crop_skips_remaining_crops_and_rolls_back_frame(monkeypatch):
    graph = flow('input', 'detector', 'tracker', 'object_crop', 'classifier', 'result')
    stop = threading.Event()
    classified = []
    cancelling = False

    def predict(kind, image, size, model_path=None, device='cpu', iou=.7):
        if kind == 'detector':
            return {'detections': [{'bbox': [offset, 0, offset+8, 8], 'name': 'part', 'confidence': .9}
                                   for offset in (0, 10, 20)]}
        classified.append(image.shape)
        if cancelling:
            stop.set()
        return {'classes': [{'name': 'part', 'confidence': .9}]}

    monkeypatch.setattr('backend.supervised.predict', predict)
    resources = {'n1': {'model_path': '/d.pt', 'config': {'size': 32}},
                 'n4': {'model_path': '/c.pt', 'config': {'size': 16}}}
    executor = PipelineExecutor(graph, resources, stop_event=stop)
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    first = executor.process(image, 1, 0., 'fixture')
    old_states = copy.deepcopy(executor.states)
    classified.clear()
    cancelling = True
    with pytest.raises(InterruptedError, match='停止'):
        executor.process(image, 2, .1, 'fixture')
    assert classified == [(8, 8, 3)]
    assert executor.states == old_states
    assert executor.last_result == first


def test_tracker_expires_and_never_reuses_ids(monkeypatch):
    graph = flow('input', 'detector', 'tracker', 'result')
    graph['nodes'][2]['data']['params'] = {'max_missed': 1}
    boxes = [{'bbox': [1, 1, 10, 10], 'name': 'p', 'confidence': .9}]
    monkeypatch.setattr('backend.supervised.predict', lambda *a, **kw: {'detections': copy.deepcopy(boxes)})
    executor = PipelineExecutor(graph, {'n1': {'model_path': '/d.pt', 'config': {'size': 32}}})
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    first = executor.process(image, 1, 1., 'fixture')['objects'][0]['track_id']
    boxes.clear()
    assert executor.process(image, 2, 2., 'fixture')['objects'] == []
    assert executor.process(image, 3, 3., 'fixture')['objects'] == []
    boxes.append({'bbox': [1, 1, 10, 10], 'name': 'p', 'confidence': .9})
    assert executor.process(image, 4, 4., 'fixture')['objects'][0]['track_id'] != first


def test_saved_flow_pins_custom_version_and_rejects_invalid_line_params(workspace):
    from backend import custom_runner, pipelines
    if not custom_runner.runner_status()['ready']:
        pytest.skip('Real isolation backend unavailable; no host execution fallback')
    client, _ = workspace
    project = good(client.post('/api/projects', json={'name': '自由節點'}))
    pid = project['id']
    definition = good(client.post('/api/custom-nodes', json={
        'name': 'User authored', 'code': 'def run(payload, state, params):\n    return {"outputs": {"value": 1}, "state": {}, "events": [], "metrics": {}}',
        'params_schema': {'type': 'object', 'properties': {'line': {'type': 'line',
            'default': {'x1': .2, 'y1': .5, 'x2': .8, 'y2': .5}}}},
    }))
    graph = flow('input', 'custom_logic', 'result')
    graph['name'] = 'Manually connected'
    graph['nodes'][1]['data'].update(definition_id=definition['id'], definition_version=1)
    saved = good(client.post(f'/api/projects/{pid}/pipelines', json=graph))
    assert saved['nodes'][1]['data']['params']['line']['x1'] == .2
    updated = {**definition, 'code': definition['code'].replace('"value": 1', '"value": 2')}
    updated.pop('code_hash')
    good(client.post(f'/api/custom-nodes/{definition["id"]}/versions', json=updated))
    image_id = api.add_image(pid, 'preview.png', np.zeros((30, 40, 3), dtype=np.uint8))
    result = good(client.post(f'/api/projects/{pid}/pipelines/{saved["id"]}/preview', json={'image_id': image_id}))
    assert result['outputs']['n1']['value'] == 1
    tampered = copy.deepcopy(saved)
    tampered['nodes'][1]['data']['definition_version'] = 2
    with pytest.raises(ValueError, match='雜湊'):
        pipelines.build_executor(pid, tampered)
    graph['nodes'][1]['data']['params'] = {'line': {'x1': -.1, 'y1': .5, 'x2': .8, 'y2': .5}}
    assert client.post(f'/api/projects/{pid}/pipelines', json=graph).status_code == 422
    assert len(good(client.get(f'/api/projects/{pid}/pipelines'))) == 1


def test_pipeline_model_binding_cannot_change_after_save(workspace):
    import hashlib
    from backend import lifecycle, pipelines
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'Model pin'}))['id']
    model_dir = api.project_dir(pid) / 'fixture-job' / 'artifact'
    model_dir.mkdir(parents=True)
    weight = model_dir / 'model.pt'
    weight.write_bytes(b'checksum fixture, deliberately not an inference model')
    artifact = {'id': 'fixture-model', 'job_id': 'fixture-job', 'method': 'detector',
                'sources': [], 'config': {'size': 32, 'device': 'cpu'},
                'metadata': {'checkpoint_sha256': hashlib.sha256(weight.read_bytes()).hexdigest()}}
    lifecycle.save_record('artifacts', pid, artifact)
    graph = flow('input', 'detector', 'result')
    graph['name'] = 'Bound model'
    graph['nodes'][1]['data']['artifact_id'] = artifact['id']
    saved = good(client.post(f'/api/projects/{pid}/pipelines', json=graph))
    executor = pipelines.build_executor(pid, saved)
    executor.close()
    artifact['config']['size'] = 64
    lifecycle.save_record('artifacts', pid, artifact)
    with pytest.raises(ValueError, match='模型產物已變更'):
        pipelines.build_executor(pid, saved)
