"""A manually connected counting flow uses real user Python and stable tracks."""

import numpy as np

from backend.custom_nodes import validate_definition
from backend.pipeline_runtime import PipelineExecutor
from test_custom_node_checks import CROSSING_SOURCE


def test_tracked_crossings_feed_custom_dedup_counter_without_template(monkeypatch):
    crossing = validate_definition({'name': '自訂跨線', 'code': CROSSING_SOURCE,
        'params_schema': {'type': 'object', 'properties': {'line': {
            'type': 'object', 'format': 'line',
            'default': {'x1': .5, 'y1': .2, 'x2': .5, 'y2': .8}}}}})
    counting = validate_definition({'name': '自訂去重', 'code': '''
def run(payload, state, params):
    seen = state.get('seen', [])
    for event in payload['events']:
        key = [event.get('run_epoch'), event.get('track_id'), event.get('line_id')]
        if event.get('type') == 'crossed' and key not in seen:
            seen.append(key)
    return {'outputs': {}, 'state': {'seen': seen}, 'events': [],
            'metrics': {'total': len(seen)}}
'''})
    nodes = [
        {'id': 'image', 'data': {'kind': 'input'}},
        {'id': 'locate', 'data': {'kind': 'detector'}},
        {'id': 'identity', 'data': {'kind': 'tracker'}},
        {'id': 'cross', 'data': {'kind': 'custom_logic', 'definition_snapshot': crossing}},
        {'id': 'count', 'data': {'kind': 'custom_logic', 'definition_snapshot': counting}},
        {'id': 'display', 'data': {'kind': 'result'}},
    ]
    graph = {'nodes': nodes, 'edges': [
        {'id': f'wire-{index}', 'source': a['id'], 'target': b['id']}
        for index, (a, b) in enumerate(zip(nodes, nodes[1:]))]}
    location = [70]

    def predict(*args, **kwargs):
        x = location[0]
        return {'detections': [{'bbox': [x-4, 46, x+4, 54],
                                'name': 'product', 'confidence': .95}]}

    monkeypatch.setattr('backend.supervised.predict', predict)
    executor = PipelineExecutor(graph, {'locate': {'model_path': '/trusted-detector.pt',
                                                   'config': {'size': 100}}})
    try:
        totals, identities = [], []
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        for frame_id, x in enumerate([70, 60, 49, 40, 49, 60, 49, 40], 1):
            location[0] = x
            result = executor.process(image, frame_id, frame_id / 10)
            totals.append(result['metrics']['count']['total'])
            identities.append(result['objects'][0]['track_id'])
        assert totals == [0, 0, 0, 1, 1, 1, 1, 1]
        assert len(set(identities)) == 1
        assert executor.process(image, 8, .8)['metrics']['count']['total'] == 1
        assert result['events'][0]['node_id'] == 'cross'
    finally:
        executor.close()
