"""Bounding-box contact counts are independent from center-crossing events."""

import numpy as np
import pytest

from backend.application_nodes import standard_definitions
from backend.custom_node_checks import frame_payload
from backend.custom_nodes import test_definition as run_examples, validate_definition
from backend.custom_runner import CustomRunner, pixel_params
from backend.pipeline_runtime import PipelineExecutor


@pytest.fixture
def definition():
    return validate_definition(next(node for node in standard_definitions()
        if node['id'] == 'application-line-contact-count'))


def product(box, identity=7, **fields):
    return {'object_id': f'product-{identity}', 'track_id': identity,
            'observed': True, 'bbox': box, 'label': 'product',
            'confidence': .99, **fields}


def run_frame(runner, definition, objects, state=None, params=None, index=1, epoch='epoch-one'):
    payload = frame_payload(index, objects)
    payload['frame']['run_epoch'] = epoch
    resolved = pixel_params(params or {}, definition['params_schema'], payload['frame'])
    return runner.run(definition, payload, state or {}, resolved)


def test_contact_node_is_editable_generic_and_ships_runnable_examples(definition):
    assert definition['purpose'] == 'generic'
    assert definition['requirements'] == {'requires': ['tracking'], 'provides': ['count_metrics']}
    assert definition['params_schema']['properties']['line']['format'] == 'line'
    assert all(case.get('expected') for case in definition['tests'])
    result = run_examples(definition)
    assert result['passed'], result


@pytest.mark.parametrize(('line', 'box', 'expected'), [
    ({'x1': .5, 'y1': .1, 'x2': .5, 'y2': .9}, [46, 46, 54, 54], 1),
    ({'x1': .5, 'y1': .1, 'x2': .5, 'y2': .9}, [40, 46, 50, 54], 1),
    ({'x1': .5, 'y1': .1, 'x2': .5, 'y2': .9}, [50, 90, 60, 100], 1),
    ({'x1': .5, 'y1': .1, 'x2': .5, 'y2': .9}, [45, 91, 55, 99], 0),
    ({'x1': .5, 'y1': .9, 'x2': .5, 'y2': .1}, [40, 46, 50, 54], 1),
    ({'x1': .1, 'y1': .5, 'x2': .9, 'y2': .5}, [46, 40, 54, 50], 1),
    ({'x1': .1, 'y1': .5, 'x2': .9, 'y2': .5}, [91, 45, 99, 55], 0),
    ({'x1': .1, 'y1': .1, 'x2': .9, 'y2': .9}, [46, 46, 54, 54], 1),
    ({'x1': .1, 'y1': .1, 'x2': .9, 'y2': .9}, [40, 30, 50, 40], 1),
    ({'x1': .1, 'y1': .1, 'x2': .9, 'y2': .9}, [10, 50, 20, 60], 0),
])
def test_contact_uses_actual_finite_segment_including_boundaries(definition, line, box, expected):
    with CustomRunner() as runner:
        result = run_frame(runner, definition, [product(box)], params={'line': line})
    assert result['metrics']['total'] == expected
    assert len(result['events']) == expected
    if expected:
        assert result['events'][0] == {'type': 'line_contact', 'track_id': 7,
            'line_id': 'count-line', 'run_epoch': 'epoch-one', 'frame_id': 1, 'label': 'product'}


def test_contact_counts_on_first_box_touch_before_center_crosses_only_once(definition):
    state = {}
    with CustomRunner() as runner:
        for index, box in enumerate([[35, 40, 45, 60], [40, 40, 50, 60],
                                      [40, 40, 50, 60], [60, 40, 70, 60],
                                      [45, 40, 55, 60]], 1):
            result = run_frame(runner, definition, [product(box)], state, index=index)
            state = result['state']
            assert result['metrics']['total'] == (0 if index == 1 else 1)
            assert len(result['events']) == (1 if index == 2 else 0)


def test_motion_jump_past_line_is_not_an_observed_box_touch(definition):
    with CustomRunner() as runner:
        first = run_frame(runner, definition, [product([30, 40, 40, 60])])
        second = run_frame(runner, definition, [product([60, 40, 70, 60])], first['state'], index=2)
    assert second['metrics']['total'] == 0
    assert second['events'] == []


def test_predicted_or_untracked_objects_do_not_count(definition):
    objects = [product([45, 40, 55, 60], 1, observed=False),
               product([45, 40, 55, 60], None),
               product([45, 40, 55, 60], True),
               product([45, 40, 55, 60], '')]
    with CustomRunner() as runner:
        first = run_frame(runner, definition, objects)
        second = run_frame(runner, definition, [product([45, 40, 55, 60], 1)], first['state'], index=2)
    assert first['metrics']['total'] == 0
    assert second['metrics']['total'] == 1


def test_identity_is_typed_and_scoped_to_epoch_and_line(definition):
    objects = [product([45, 40, 55, 60], 7), product([45, 40, 55, 60], '7')]
    with CustomRunner() as runner:
        first = run_frame(runner, definition, objects)
        second = run_frame(runner, definition, objects, first['state'],
                           {'line_id': 'second-line'}, index=2)
        third = run_frame(runner, definition, objects, second['state'], index=3, epoch='new-epoch')
        restarted = run_frame(runner, definition, objects, {}, index=4, epoch='new-session')
    assert first['metrics']['total'] == 2
    assert second['metrics']['total'] == 4
    assert third['metrics']['total'] == 6
    assert restarted['metrics']['total'] == 2


def test_decision_label_takes_precedence_and_unknown_is_preserved(definition):
    objects = [product([45, 40, 55, 60], 1, decision_label='apple', label='fruit'),
               product([45, 40, 55, 60], 2, decision_label='UNKNOWN', label='fruit'),
               product([45, 40, 55, 60], 3, label='pear'),
               product([45, 40, 55, 60], 4, label='')]
    with CustomRunner() as runner:
        result = run_frame(runner, definition, objects)
    assert result['metrics'] == {'total': 4, 'by_class': {'apple': 1, 'UNKNOWN': 2, 'pear': 1}}
    assert [event['label'] for event in result['events']] == ['apple', 'UNKNOWN', 'pear', 'UNKNOWN']


def test_capacity_stops_without_evicting_counted_identity(definition):
    params = {'max_keys': 1}
    with CustomRunner() as runner:
        first = run_frame(runner, definition, [product([45, 40, 55, 60], 1)], params=params)
        repeated = run_frame(runner, definition, [product([45, 40, 55, 60], 1)], first['state'], params, 2)
        assert repeated['metrics']['total'] == 1
        with pytest.raises(ValueError, match='最多記錄產品數量'):
            run_frame(runner, definition, [product([45, 40, 55, 60], 2)], repeated['state'], params, 3)
    assert len(first['state']['seen']) == 1
    assert first['state']['total'] == 1


def test_duplicate_observed_id_is_rejected(definition):
    with CustomRunner() as runner:
        with pytest.raises(ValueError, match='duplicate track_id'):
            run_frame(runner, definition, [product([45, 40, 55, 60]), product([40, 40, 50, 60])])


def test_roi_detector_tracker_and_contact_node_count_original_frame_box_touch(definition, monkeypatch):
    kinds = ['input', 'detection_roi', 'detector', 'tracker', 'custom_logic', 'result']
    nodes = [{'id': kind, 'data': {'kind': kind, 'params': {}}} for kind in kinds]
    nodes[1]['data']['params'] = {'roi': {'x': .25, 'y': .2, 'w': .5, 'h': .6}}
    nodes[4]['data']['definition_snapshot'] = definition
    graph = {'nodes': nodes, 'edges': [
        {'id': f'edge-{index}', 'source': source, 'target': target}
        for index, (source, target) in enumerate(zip(kinds, kinds[1:]))]}
    resources = {'detector': {'model_path': '/fixture.pt', 'config': {'size': 64}}}
    colors = {'apple': (120, 20, 30), 'pear': (40, 130, 50)}
    outside_color = (255, 0, 0)
    supplied_images = []

    def predict(kind, supplied, *args, **kwargs):
        assert kind == 'detector'
        assert supplied.shape == (60, 100, 3)
        # A separate target always exists outside the ROI. The detector never
        # receives those pixels; returning no object for an empty ROI is real.
        assert not np.any(np.all(supplied == outside_color, axis=2))
        supplied_images.append(supplied.copy())
        detections = []
        for label, color in colors.items():
            ys, xs = np.where(np.all(supplied == color, axis=2))
            if len(xs):
                detections.append({'name': label, 'confidence': .99,
                    'bbox': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]})
        return {'detections': detections}

    monkeypatch.setattr('backend.supervised.predict', predict)
    observations = [None, ('apple', [30, 20, 40, 40]),
                    ('apple', [40, 20, 50, 40]), ('apple', [40, 20, 50, 40]),
                    ('apple', [45, 20, 55, 40]), None,
                    ('apple', [40, 20, 50, 40]), ('pear', [40, 5, 50, 15])]
    results = []
    executor = PipelineExecutor(graph, resources, session_id='roi-contact', run_epoch='roi-epoch')
    try:
        for frame_id, observation in enumerate(observations, 1):
            image = np.zeros((100, 200, 3), dtype=np.uint8)
            image[40:60, 10:30] = outside_color
            image[20:80, 50:150] = (10, 10, 10)
            if observation:
                label, (left, top, right, bottom) = observation
                image[top + 20:bottom + 20, left + 50:right + 50] = colors[label]
            result = executor.process(image, frame_id, timestamp=frame_id / 10)
            results.append(result)
            assert np.array_equal(supplied_images[-1], image[20:80, 50:150])
            assert result['frame']['width'] == 200 and result['frame']['height'] == 100
            assert result['outputs']['detection_roi']['bbox'] == [50, 20, 150, 80]
    finally:
        executor.close()

    assert len(supplied_images) == len(observations)
    assert [result['metrics']['custom_logic']['total'] for result in results] == [0, 0, 1, 1, 1, 1, 1, 2]
    assert results[0]['objects'] == results[5]['objects'] == []
    assert results[0]['events'] == results[5]['events'] == []
    first_touch = results[2]['objects'][0]
    assert first_touch['bbox'] == [90., 40., 100., 60.]
    assert (first_touch['bbox'][0] + first_touch['bbox'][2]) / 2 < 100
    assert {results[index]['objects'][0]['track_id'] for index in (1, 2, 3, 4, 6)} == {'1'}
    assert results[2]['events'] == [{'type': 'line_contact', 'track_id': '1',
        'line_id': 'count-line', 'run_epoch': 'roi-epoch', 'frame_id': 3,
        'label': 'apple', 'node_id': 'custom_logic'}]
    assert all(results[index]['events'] == [] for index in (0, 1, 3, 4, 5, 6))
    assert results[-1]['metrics']['custom_logic'] == {'total': 2, 'by_class': {'apple': 1, 'pear': 1}}
