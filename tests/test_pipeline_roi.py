"""ROI inference uses only selected pixels and keeps original-frame geometry."""
import copy

import numpy as np
import pytest

from backend.pipeline_runtime import PipelineExecutor, detection_roi_bounds, validate_graph
from backend.pipelines import PipelineCreate


def flow(*kinds, roi=None):
    nodes = [{'id': f'n{i}', 'position': {'x': i * 250, 'y': 0},
              'data': {'kind': kind, 'params': {}}} for i, kind in enumerate(kinds)]
    for node in nodes:
        if node['data']['kind'] == 'detection_roi' and roi is not None:
            node['data']['params']['roi'] = copy.deepcopy(roi)
    return {'name': 'ROI test', 'nodes': nodes,
            'edges': [{'id': f'e{i}', 'source': f'n{i}', 'target': f'n{i+1}'}
                      for i in range(len(nodes)-1)]}


def test_roi_api_contract_accepts_freely_connected_detection_roi():
    graph = flow('input', 'detection_roi', 'detector', 'result')
    parsed = PipelineCreate.model_validate(graph).model_dump()
    assert [node['data']['kind'] for node in validate_graph(parsed)] == [
        'input', 'detection_roi', 'detector', 'result']


def test_roi_detector_receives_only_selected_pixels_and_restores_original_boxes(monkeypatch):
    graph = flow('input', 'detection_roi', 'detector', 'tracker', 'object_crop', 'classifier', 'result',
                 roi={'x': .25, 'y': .2, 'w': .5, 'h': .6})
    image = np.full((100, 200, 3), 250, dtype=np.uint8)
    image[20:80, 50:150] = (10, 20, 30)
    image[30:60, 60:90] = (40, 50, 60)
    seen = []

    def predict(kind, supplied, *args, **kwargs):
        seen.append((kind, supplied.copy()))
        if kind == 'detector':
            return {'detections': [{'bbox': [10, 10, 40, 40], 'confidence': .99, 'name': 'product'}]}
        return {'classes': [{'name': 'apple', 'confidence': .9}]}

    monkeypatch.setattr('backend.supervised.predict', predict)
    resources = {node_id: {'model_path': '/fixture.pt', 'config': {'size': 64}}
                 for node_id in ('n2', 'n5')}
    result = PipelineExecutor(graph, resources).process(image, 1, 0.)

    assert len(seen) == 2
    assert np.array_equal(seen[0][1], image[20:80, 50:150])
    assert np.array_equal(seen[1][1], image[30:60, 60:90])
    assert result['frame']['width'] == 200 and result['frame']['height'] == 100
    assert result['outputs']['n1']['bbox'] == [50, 20, 150, 80]
    assert result['objects'][0]['bbox'] == [60., 30., 90., 60.]
    assert result['objects'][0]['crop_bbox'] == [60, 30, 90, 60]
    assert result['objects'][0]['track_id'] == '1'
    assert result['objects'][0]['classification']['label'] == 'apple'


def test_roi_preprocessing_keeps_roi_offset_and_scale(monkeypatch):
    graph = flow('input', 'detection_roi', 'preprocess', 'detector', 'result',
                 roi={'x': .25, 'y': .2, 'w': .5, 'h': .6})
    graph['nodes'][2]['data']['params']['size'] = 20
    image = np.full((100, 200, 3), 250, dtype=np.uint8)
    image[20:80, 50:150] = (10, 20, 30)

    def predict(kind, supplied, *args, **kwargs):
        assert supplied.shape == (20, 20, 3)
        assert np.all(supplied == (10, 20, 30))
        return {'detections': [{'bbox': [2, 5, 10, 15], 'confidence': .99, 'name': 'product'}]}

    monkeypatch.setattr('backend.supervised.predict', predict)
    resource = {'n3': {'model_path': '/fixture.pt', 'config': {'size': 64}}}
    result = PipelineExecutor(graph, resource).process(image, 1, 0.)
    assert result['objects'][0]['bbox'] == [60., 35., 100., 65.]


def test_roi_clips_partial_boxes_and_discards_empty_outside_nonfinite_predictions(monkeypatch):
    graph = flow('input', 'detection_roi', 'detector', 'result',
                 roi={'x': .25, 'y': .2, 'w': .5, 'h': .6})
    boxes = [[-10, -10, 40, 40], [80, 40, 120, 80],
             [-20, 10, -1, 20], [101, 10, 120, 20], [10, 61, 20, 70],
             [10, -20, 20, -1], [20, 10, 20, 30], [40, 10, 20, 30],
             [float('nan'), 10, 20, 30], [10, 10, float('inf'), 30]]
    detections = [{'bbox': box, 'confidence': .99, 'name': 'product'} for box in boxes]
    detections.append({'bbox': [0, 0, 10, 10], 'confidence': float('nan'), 'name': 'product'})
    monkeypatch.setattr('backend.supervised.predict', lambda *a, **kw: {'detections': detections})
    resource = {'n2': {'model_path': '/fixture.pt', 'config': {'size': 64}}}
    result = PipelineExecutor(graph, resource).process(np.zeros((100, 200, 3), np.uint8), 1, 0.)
    assert [obj['bbox'] for obj in result['objects']] == [
        [50., 20., 90., 60.], [130., 60., 150., 80.]]


def test_omitted_roi_is_full_frame_and_no_detections_is_valid(monkeypatch):
    graph = flow('input', 'detection_roi', 'detector', 'result')
    image = np.arange(7 * 11 * 3, dtype=np.uint8).reshape((7, 11, 3))

    def predict(kind, supplied, *args, **kwargs):
        assert np.array_equal(supplied, image)
        return {'detections': []}

    monkeypatch.setattr('backend.supervised.predict', predict)
    resource = {'n2': {'model_path': '/fixture.pt', 'config': {'size': 64}}}
    result = PipelineExecutor(graph, resource).process(image, 1, 0.)
    assert result['objects'] == []
    assert result['outputs']['n1']['bbox'] == [0, 0, 11, 7]


@pytest.mark.parametrize(('roi', 'width', 'height', 'expected'), [
    ({'x': .2, 'y': .2, 'w': .3, 'h': .3}, 11, 7, [2, 1, 6, 4]),
    ({'x': .1, 'y': .1, 'w': .2, 'h': .2}, 100, 100, [10, 10, 30, 30]),
    ({'x': .5, 'y': .5, 'w': 1.e-20, 'h': 1.e-20}, 10, 10, [5, 5, 6, 6]),
])
def test_roi_pixel_bounds_do_not_add_pixels_due_to_roundoff(roi, width, height, expected):
    assert detection_roi_bounds({'roi': roi}, width, height) == expected


@pytest.mark.parametrize('roi', [
    None, [], {}, {'x': 0, 'y': 0, 'w': 1},
    {'x': True, 'y': 0, 'w': .5, 'h': 1},
    {'x': 0, 'y': 0, 'w': False, 'h': 1},
    {'x': 0, 'y': '0', 'w': 1, 'h': 1},
    {'x': float('nan'), 'y': 0, 'w': 1, 'h': 1},
    {'x': 0, 'y': 0, 'w': float('inf'), 'h': 1},
    {'x': -.1, 'y': 0, 'w': .5, 'h': 1},
    {'x': 0, 'y': 0, 'w': 0, 'h': 1},
    {'x': 0, 'y': 0, 'w': 1, 'h': -.1},
    {'x': .5, 'y': 0, 'w': .6, 'h': 1},
    {'x': 0, 'y': .5, 'w': 1, 'h': .6},
])
def test_roi_rejects_invalid_normalized_rectangles(roi):
    graph = flow('input', 'detection_roi', 'detector', 'result')
    graph['nodes'][1]['data']['params']['roi'] = roi
    with pytest.raises(ValueError, match='ROI|roi'):
        validate_graph(graph)


@pytest.mark.parametrize('kinds', [
    ('input', 'detection_roi', 'result'),
    ('input', 'detection_roi', 'detection_roi', 'detector', 'result'),
    ('input', 'detector', 'detection_roi', 'result'),
    ('input', 'preprocess', 'detection_roi', 'detector', 'result'),
    ('input', 'classifier', 'detection_roi', 'detector', 'result'),
    ('input', 'detection_roi', 'classifier', 'detector', 'result'),
])
def test_roi_requires_single_region_before_image_processing_and_a_detector(kinds):
    with pytest.raises(ValueError, match='ROI'):
        validate_graph(flow(*kinds))
