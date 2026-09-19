"""Independent checks catch plausible wrong generated counting/classification code."""

from backend.custom_nodes import validate_definition
from backend.custom_node_checks import check_generated_definition


# This is test-authored code passed through the public custom-node ABI, never a
# node preset or application graph offered to users.
CROSSING_SOURCE = '''
import math

def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]

def difference(a, b):
    return [a[0] - b[0], a[1] - b[1]]

def intersects(previous, current, a, b):
    movement, line = difference(current, previous), difference(b, a)
    denominator = cross(movement, line)
    if abs(denominator) < 1e-9:
        return False
    delta = difference(a, previous)
    t, u = cross(delta, line) / denominator, cross(delta, movement) / denominator
    return 0 <= t <= 1 and 0 <= u <= 1

def run(payload, state, params):
    line = params.get('line', {'x1': 50, 'y1': 20, 'x2': 50, 'y2': 80})
    a, b = [line['x1'], line['y1']], [line['x2'], line['y2']]
    vector = difference(b, a)
    length = math.hypot(*vector)
    now, epoch = payload['frame']['timestamp'], payload['frame']['run_epoch']
    gap = params.get('max_gap_seconds', 1)
    tracks = {key: value for key, value in state.get('tracks', {}).items()
              if now - value['time'] <= gap}
    events = []
    for obj in payload['objects']:
        if 'track_id' not in obj:
            continue
        key = str(epoch) + ':' + str(obj['track_id'])
        if not obj.get('observed', False):
            tracks.pop(key, None)
            continue
        box = obj['bbox']
        point = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        distance = cross(vector, difference(point, a)) / length
        margin = params.get('margin', 2)
        side = 1 if distance > margin else -1 if distance < -margin else 0
        previous = tracks.get(key)
        if previous is None:
            if len(tracks) >= params.get('max_tracks', 100):
                raise ValueError('track capacity reached')
            tracks[key] = {'point': point, 'side': side, 'time': now,
                           'candidate': 0, 'confirmations': 0}
            continue
        stable = previous['side']
        candidate = previous['candidate']
        confirmations = previous['confirmations']
        if stable and intersects(previous['point'], point, a, b):
            candidate = -stable
            confirmations = 0
        if side == stable:
            candidate, confirmations = 0, 0
        elif side and side == candidate:
            confirmations += 1
            if confirmations >= params.get('confirm_frames', 1):
                direction = 'positive' if side > 0 else 'negative'
                if params.get('direction', 'both') in ('both', direction):
                    events.append({'type': 'crossed', 'track_id': obj['track_id'],
                        'line_id': params.get('line_id', 'line-a'), 'run_epoch': epoch,
                        'frame_id': payload['frame']['frame_id'], 'direction': direction,
                        'label': obj.get('decision_label', obj.get('label', 'UNKNOWN'))})
                stable, candidate, confirmations = side, 0, 0
        elif side:
            stable, candidate, confirmations = side, 0, 0
        tracks[key] = {'point': point, 'side': stable, 'time': now,
                       'candidate': candidate, 'confirmations': confirmations}
    return {'outputs': {}, 'state': {'tracks': tracks}, 'events': events, 'metrics': {}}
'''


def definition(code):
    return validate_definition({'name': 'acceptance fixture', 'code': code})


def test_independent_count_check_rejects_naive_per_event_increment():
    result = check_generated_definition(definition('''
def run(payload, state, params):
    total = state.get('total', 0) + len(payload['events'])
    return {'outputs': {}, 'state': {'total': total}, 'events': [],
            'metrics': {'total': total}}
'''), 'count')
    assert result['passed'] is False
    assert '第 2 筆' in result['error']


def test_real_python_can_deduplicate_counted_products_per_line():
    result = check_generated_definition(definition('''
def run(payload, state, params):
    seen = state.get('seen', [])
    total = state.get('total', 0)
    by_class = state.get('by_class', {})
    for event in payload['events']:
        if event.get('type') != 'crossed':
            continue
        key = [event['run_epoch'], event['track_id'], event['line_id']]
        if key in seen:
            continue
        if len(seen) >= params.get('max_keys', 100):
            raise ValueError('capacity')
        seen.append(key)
        total += 1
        label = event.get('label', 'UNKNOWN')
        by_class[label] = by_class.get(label, 0) + 1
    return {'outputs': {}, 'state': {'seen': seen, 'total': total, 'by_class': by_class},
            'events': [], 'metrics': {'total': total, 'by_class': by_class}}
'''), 'count')
    assert result['passed'] is True, result


def test_independent_classification_check_rejects_unconditional_mapping():
    result = check_generated_definition(definition('''
def run(payload, state, params):
    objects = []
    for item in payload['objects']:
        label = (item.get('classification') or {}).get('label', 'UNKNOWN')
        objects.append({**item, 'decision_label': label,
                        'route': params.get('routes', {}).get(label, 'REVIEW')})
    return {'outputs': {'objects': objects}, 'state': {}, 'events': [], 'metrics': {}}
'''), 'classification')
    assert result['passed'] is False
    assert 'item-1' in result['error']


def test_real_python_can_route_multiple_classes_with_individual_thresholds():
    result = check_generated_definition(definition('''
def run(payload, state, params):
    objects = []
    for item in payload['objects']:
        pred = item.get('classification') or {}
        label = pred.get('label', 'UNKNOWN')
        threshold = params.get('thresholds', {}).get(label, params.get('default_threshold', .8))
        routes = params.get('routes', {})
        confidence = pred.get('confidence')
        accepted = (label in routes and isinstance(confidence, (int, float))
                    and not isinstance(confidence, bool) and 0 <= confidence <= 1
                    and confidence >= threshold)
        objects.append({**item, 'decision_label': label if accepted else 'UNKNOWN',
                        'route': routes[label] if accepted else 'REVIEW'})
    return {'outputs': {'objects': objects}, 'state': {}, 'events': [], 'metrics': {}}
'''), 'classification')
    assert result['passed'] is True, result


def test_independent_crossing_check_rejects_extension_line_crossings():
    result = check_generated_definition(definition('''
def run(payload, state, params):
    events = []
    for item in payload['objects']:
        key = str(item['track_id'])
        x = (item['bbox'][0] + item['bbox'][2]) / 2
        prev = state.get(key)
        if prev is not None and prev > 50 and x < 50:
            events.append({'type': 'crossed', 'track_id': item['track_id'],
                           'line_id': params['line_id'], 'run_epoch': payload['frame']['run_epoch'],
                           'frame_id': payload['frame']['frame_id'], 'direction': 'positive',
                           'label': item.get('decision_label', item['label'])})
        state[key] = x
    return {'outputs': {}, 'state': state, 'events': events, 'metrics': {}}
'''), 'crossing')
    assert result['passed'] is False
    assert '延伸線' in result['error']


def test_real_python_supports_finite_line_crossing_with_hysteresis():
    result = check_generated_definition(definition(CROSSING_SOURCE), 'crossing')
    assert result['passed'] is True, result


def test_custom_crossing_state_confirms_sides_and_rejects_observation_gaps():
    from backend.custom_runner import CustomRunner
    from backend.custom_node_checks import frame_payload, observed

    raw = definition(CROSSING_SOURCE)
    params = {'confirm_frames': 2, 'direction': 'positive', 'max_gap_seconds': .5}
    with CustomRunner() as runner:
        state, events = {}, []
        for index, x in enumerate([70, 49, 30, 25], 1):
            result = runner.run(raw, frame_payload(index, [observed(x)]), state, params)
            state = result['state']
            events.extend(result['events'])
        assert len(events) == 1
        assert events[0] == {'type': 'crossed', 'track_id': 7, 'line_id': 'line-a',
                             'run_epoch': 'epoch-one', 'frame_id': 4,
                             'direction': 'positive', 'label': 'part'}
        first = runner.run(raw, frame_payload(1, [observed(70)]), {}, params)
        missing = runner.run(raw, frame_payload(2, [observed(30, reliable=False)]), first['state'], params)
        after_gap = runner.run(raw, frame_payload(3, [observed(25)]), missing['state'], params)
        assert after_gap['events'] == []
        first = runner.run(raw, frame_payload(1, [observed(70)]), {}, params)
        expired = runner.run(raw, frame_payload(20, [observed(30)]), first['state'], params)
        assert expired['events'] == []


def test_classification_checks_reject_rules_that_crash_on_missing_prediction():
    result = check_generated_definition(definition('''
def run(payload, state, params):
    objects = []
    for item in payload['objects']:
        prediction = item['classification']
        label = prediction['label']
        threshold = params.get('thresholds', {}).get(label, params.get('default_threshold', .8))
        accepted = label in params.get('routes', {}) and prediction['confidence'] >= threshold
        objects.append({**item, 'decision_label': label if accepted else 'UNKNOWN',
                        'route': params['routes'][label] if accepted else 'REVIEW'})
    return {'outputs': {'objects': objects}, 'state': {}, 'events': [], 'metrics': {}}
'''), 'classification')
    assert result['passed'] is False
    assert result['error']


def test_generic_checks_reject_invented_object_identity():
    result = check_generated_definition(definition('''
def run(payload, state, params):
    objects = [{**item, 'object_id': 'invented'} for item in payload['objects']]
    return {'outputs': {'objects': objects}, 'state': {}, 'events': [], 'metrics': {}}
'''))
    assert result['passed'] is False
    assert 'object_id' in result['error']


def test_generic_checks_reject_overriding_raw_model_prediction():
    result = check_generated_definition(definition('''
def run(payload, state, params):
    objects = [{**item, 'confidence': 1.0} for item in payload['objects']]
    return {'outputs': {'objects': objects}, 'state': {}, 'events': [], 'metrics': {}}
'''))
    assert result['passed'] is False
    assert 'confidence' in result['error']


def test_generic_upstream_probe_preserves_linked_object_ids():
    from backend.custom_node_checks import frame_payload, observed

    raw = definition('''
def run(payload, state, params):
    objects = [{**obj, 'review': True} for obj in payload['outputs']['my-tracker']['objects']]
    return {'outputs': {'objects': objects}, 'state': state, 'events': [], 'metrics': {}}
''')
    sample = frame_payload(objects=[observed(25)])
    sample['outputs']['my-tracker'] = {'objects': sample['objects']}
    result = check_generated_definition(raw, sample=sample)
    assert result['passed'] is True, result
    assert sample['objects'][0].get('review') is None


def test_independent_crossing_cases_use_declared_initial_state():
    raw = definition(CROSSING_SOURCE.replace("state.get('tracks', {})", "state['tracks']"))
    raw['initial_state'] = {'tracks': {}}
    result = check_generated_definition(raw, 'crossing')
    assert result['passed'] is True, result


def test_classification_probe_respects_closed_product_and_route_schemas():
    raw = definition('''
def run(payload, state, params):
    objects = []
    for item in payload['objects']:
        pred = item.get('classification') or {}
        label, confidence = pred.get('label', 'UNKNOWN'), pred.get('confidence')
        threshold = params['thresholds'].get(label, params['default_threshold'])
        accepted = (label in params['routes'] and isinstance(confidence, (int, float))
                    and not isinstance(confidence, bool) and 0 <= confidence <= 1
                    and confidence >= threshold)
        objects.append({**item, 'decision_label': label if accepted else 'UNKNOWN',
                        'route': params['routes'][label] if accepted else 'REVIEW'})
    return {'outputs': {'objects': objects}, 'state': {}, 'events': [], 'metrics': {}}
''')
    raw['params_schema'] = {'type': 'object', 'additionalProperties': False, 'properties': {
        'routes': {'type': 'object', 'additionalProperties': False,
                   'properties': {label: {'type': 'string'} for label in ('apple', 'banana', 'pear')},
                   'default': {'apple': 'fruit-a', 'banana': 'fruit-b', 'pear': 'fruit-c'}},
        'thresholds': {'type': 'object', 'additionalProperties': False,
                       'properties': {label: {'type': 'number'} for label in ('apple', 'banana')},
                       'default': {'apple': .9, 'banana': .7}},
        'default_threshold': {'type': 'number', 'default': .8}}}
    raw['output_schema'] = {'type': 'object', 'properties': {'objects': {'type': 'array', 'items': {
        'type': 'object', 'properties': {'decision_label': {'type': 'string', 'enum': ['apple', 'banana', 'pear', 'UNKNOWN']},
                                       'route': {'type': 'string', 'enum': ['fruit-a', 'fruit-b', 'fruit-c', 'REVIEW']}}}}}}
    result = check_generated_definition(raw, 'classification')
    assert result['passed'] is True, result


def test_count_probe_respects_declared_capacity_minimum():
    raw = definition('''
def run(payload, state, params):
    seen, counts = state.get('seen', []), state.get('counts', {})
    for event in payload['events']:
        if event.get('type') != 'crossed':
            continue
        key = [event['run_epoch'], event['track_id'], event['line_id']]
        if key in seen:
            continue
        if len(seen) >= params['max_keys']:
            raise ValueError('capacity')
        seen.append(key)
        label = event.get('label', 'UNKNOWN')
        counts[label] = counts.get(label, 0) + 1
    return {'outputs': {}, 'state': {'seen': seen, 'counts': counts}, 'events': [],
            'metrics': {'total': len(seen), 'by_class': counts}}
''')
    raw['params_schema'] = {'type': 'object', 'additionalProperties': False,
        'properties': {'max_keys': {'type': 'integer', 'minimum': 5, 'maximum': 20, 'default': 10}}}
    result = check_generated_definition(raw, 'count')
    assert result['passed'] is True, result


def test_classification_probe_catches_ignored_per_class_threshold_with_empty_defaults():
    raw = definition('''
def run(payload, state, params):
    objects = []
    for item in payload['objects']:
        prediction = item.get('classification') or {}
        label, confidence = prediction.get('label'), prediction.get('confidence')
        accepted = (label in params['routes'] and isinstance(confidence, (int, float))
                    and not isinstance(confidence, bool) and 0 <= confidence <= 1
                    and confidence >= params['default_threshold'])
        objects.append({**item, 'decision_label': label if accepted else 'UNKNOWN',
                        'route': params['routes'][label] if accepted else 'REVIEW'})
    return {'outputs': {'objects': objects}, 'state': {}, 'events': [], 'metrics': {}}
''')
    raw['params_schema'] = {'type': 'object', 'properties': {
        'routes': {'type': 'object', 'default': {'apple': 'lane-1', 'banana': 'lane-2'}},
        'thresholds': {'type': 'object', 'default': {}},
        'default_threshold': {'type': 'number', 'default': .8}}}
    result = check_generated_definition(raw, 'classification')
    assert result['passed'] is False
