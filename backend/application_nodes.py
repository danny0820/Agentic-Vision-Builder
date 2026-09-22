"""Editable application building blocks; deliberately no complete flow templates.

Definitions use the same Python ABI, versioning and sandbox as user-authored
nodes. A fresh library receives version 1; subsequent edits always take priority.
"""

import json
import time


CROSSING_SOURCE = '''import json
import math


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def segment_intersects(p, q, a, b):
    movement = [q[0] - p[0], q[1] - p[1]]
    line = [b[0] - a[0], b[1] - a[1]]
    denominator = cross(movement, line)
    if abs(denominator) < 1e-9:
        return False
    offset = [a[0] - p[0], a[1] - p[1]]
    along_movement = cross(offset, line) / denominator
    along_line = cross(offset, movement) / denominator
    return 0 <= along_movement <= 1 and 0 <= along_line <= 1


def run(payload, state, params):
    frame = payload['frame']
    epoch, now = frame['run_epoch'], frame['timestamp']
    line = params['line']  # Platform already converted normalized endpoints to pixels.
    a, b = [line['x1'], line['y1']], [line['x2'], line['y2']]
    vector = [b[0] - a[0], b[1] - a[1]]
    length = math.hypot(*vector)
    if length == 0:
        raise ValueError('line must have nonzero length')
    scope = json.dumps([epoch, params['line_id'], a, b, params['margin'],
                        params['confirm_frames'], params['direction']], ensure_ascii=False)
    existing = state.get('tracks', {}) if state.get('scope') == scope else {}
    tracks = {key: dict(value) for key, value in existing.items()
              if 0 <= now - value['time'] <= params['max_gap_seconds']}
    events = []
    identities = set()
    for obj in payload.get('objects', []):
        identity = obj.get('track_id')
        if isinstance(identity, bool) or not isinstance(identity, (str, int)) or identity == '':
            continue
        # JSON preserves integer/string identities and cannot collide on delimiters.
        key = json.dumps(identity, ensure_ascii=False)
        if key in identities:
            raise ValueError('duplicate track_id in frame')
        identities.add(key)
        if obj.get('observed') is not True:
            tracks.pop(key, None)
            continue
        box = obj['bbox']
        point = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        distance = cross(vector, [point[0] - a[0], point[1] - a[1]]) / length
        side = 1 if distance > params['margin'] else -1 if distance < -params['margin'] else 0
        previous = tracks.get(key)
        if previous is None:
            if len(tracks) >= params['max_tracks']:
                raise ValueError('max_tracks capacity reached; reduce tracked objects or restart session')
            tracks[key] = {'point': point, 'side': side, 'time': now,
                           'candidate': 0, 'confirmations': 0}
            continue
        stable = previous['side']
        candidate, confirmations = previous['candidate'], previous['confirmations']
        # A touch alone does not establish a crossing. Enter the opposite
        # geometric side before arming confirmation outside the hysteresis band.
        if stable and distance * stable < 0 and segment_intersects(previous['point'], point, a, b):
            candidate, confirmations = -stable, 0
        if side == stable:
            candidate, confirmations = 0, 0
        elif side and side == candidate:
            confirmations += 1
            if confirmations >= params['confirm_frames']:
                direction = 'positive' if side > 0 else 'negative'
                if params['direction'] in ('both', direction):
                    label = obj.get('decision_label', obj.get('label', 'UNKNOWN'))
                    events.append({'type': 'crossed', 'track_id': identity,
                        'line_id': params['line_id'], 'run_epoch': epoch,
                        'frame_id': frame['frame_id'], 'direction': direction,
                        'label': label if isinstance(label, str) and label else 'UNKNOWN'})
                stable, candidate, confirmations = side, 0, 0
        elif side:
            # Arriving on the other side via the segment extension is not a crossing.
            stable, candidate, confirmations = side, 0, 0
        tracks[key] = {'point': point, 'side': stable, 'time': now,
                       'candidate': candidate, 'confirmations': confirmations}
    return {'outputs': {}, 'state': {'scope': scope, 'tracks': tracks},
            'events': events, 'metrics': {}}
'''


COUNT_SOURCE = '''import json


def run(payload, state, params):
    seen = dict(state.get('seen', {}))
    total = state.get('total', 0)
    by_class = dict(state.get('by_class', {}))
    for event in payload.get('events', []):
        if event.get('type') != 'crossed':
            continue
        identity = event.get('track_id')
        if isinstance(identity, bool) or not isinstance(identity, (str, int)) or identity == '':
            raise ValueError('crossed event needs an opaque track_id')
        for name in ('run_epoch', 'line_id'):
            if not isinstance(event.get(name), str) or not event[name]:
                raise ValueError('crossed event needs ' + name)
        key = json.dumps([event['run_epoch'], identity, event['line_id']], ensure_ascii=False)
        if key in seen:
            continue
        if len(seen) >= params['max_keys']:
            raise ValueError('max_keys capacity reached; restart session before counting more products')
        seen[key] = True
        total += 1
        label = event.get('label')
        if not isinstance(label, str) or not label:
            label = 'UNKNOWN'
        by_class[label] = by_class.get(label, 0) + 1
    metrics = {'total': total, 'by_class': by_class}
    return {'outputs': {}, 'state': {'seen': seen, **metrics},
            'events': [], 'metrics': metrics}
'''


CONTACT_COUNT_SOURCE = '''import json
import math


def touches_box(line, box):
    if (not isinstance(box, list) or len(box) != 4 or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) for value in box)
            or box[0] >= box[2] or box[1] >= box[3]):
        raise ValueError('bbox must be a finite rectangle with positive area')
    # Clip the finite segment against both closed rectangle intervals. Keeping
    # t in [0, 1] excludes the line extension and includes boundary/end touches.
    enter, leave = 0.0, 1.0
    for start, end, lower, upper in (
            (line['x1'], line['x2'], box[0], box[2]),
            (line['y1'], line['y2'], box[1], box[3])):
        delta = end - start
        if delta == 0:
            if start < lower or start > upper:
                return False
            continue
        first, last = (lower - start) / delta, (upper - start) / delta
        enter, leave = max(enter, min(first, last)), min(leave, max(first, last))
        if enter > leave:
            return False
    return True


def run(payload, state, params):
    frame = payload['frame']
    epoch = frame['run_epoch']
    if not isinstance(epoch, str) or not epoch:
        raise ValueError('frame needs a nonempty run_epoch')
    seen = dict(state.get('seen', {}))
    total = state.get('total', 0)
    by_class = dict(state.get('by_class', {}))
    events, identities = [], set()
    for obj in payload.get('objects', []):
        identity = obj.get('track_id')
        if isinstance(identity, bool) or not isinstance(identity, (str, int)) or identity == '':
            continue
        identity_key = json.dumps(identity, ensure_ascii=False)
        if identity_key in identities:
            raise ValueError('duplicate track_id in frame')
        identities.add(identity_key)
        if obj.get('observed') is not True:
            continue
        key = json.dumps([epoch, identity, params['line_id']], ensure_ascii=False)
        if key in seen or not touches_box(params['line'], obj.get('bbox')):
            continue
        if len(seen) >= params['max_keys']:
            raise ValueError('已達最多記錄產品數量；請重新開始檢測後再繼續計數')
        label = obj.get('decision_label')
        if not isinstance(label, str) or not label:
            label = obj.get('label')
        if not isinstance(label, str) or not label:
            label = 'UNKNOWN'
        seen[key] = True
        total += 1
        by_class[label] = by_class.get(label, 0) + 1
        events.append({'type': 'line_contact', 'track_id': identity,
                       'line_id': params['line_id'], 'run_epoch': epoch,
                       'frame_id': frame['frame_id'], 'label': label})
    metrics = {'total': total, 'by_class': by_class}
    return {'outputs': {}, 'state': {'seen': seen, **metrics},
            'events': events, 'metrics': metrics}
'''


CLASSIFICATION_SOURCE = '''import math


def valid_threshold(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and 0 <= value <= 1)


def run(payload, state, params):
    routes, thresholds = params['routes'], params['thresholds']
    if len(routes) > 128 or len(thresholds) > 128:
        raise ValueError('routes/thresholds limit is 128 classes')
    for label, route in routes.items():
        if not label or not isinstance(route, str) or not route.strip():
            raise ValueError('routes must map nonempty labels to nonempty route strings')
    for threshold in thresholds.values():
        if not valid_threshold(threshold):
            raise ValueError('thresholds values must be numbers between 0 and 1')
    objects = []
    for obj in payload.get('objects', []):
        prediction = obj.get('classification')
        if not isinstance(prediction, dict):
            prediction = {}
        label, confidence = prediction.get('label'), prediction.get('confidence')
        mapped = isinstance(label, str) and label in routes
        threshold = thresholds.get(label, params['default_threshold']) if isinstance(label, str) else params['default_threshold']
        accepted = mapped and valid_threshold(confidence) and confidence >= threshold
        objects.append({**obj, 'decision_label': label if accepted else 'UNKNOWN',
                        'route': routes[label] if accepted else 'REVIEW'})
    return {'outputs': {'objects': objects}, 'state': {}, 'events': [], 'metrics': {}}
'''


def _frame(index, objects=None, events=None):
    return {'frame': {'session_id': 'example', 'run_epoch': 'example-epoch',
                     'frame_id': index, 'timestamp': index / 10,
                     'width': 100, 'height': 100, 'source': 'example'},
            'objects': objects or [], 'events': events or [], 'outputs': {}, 'metrics': {}}


def _object(x):
    return {'object_id': 'example-product', 'track_id': 'track-1', 'observed': True,
            'bbox': [x - 4, 46, x + 4, 54], 'label': 'product', 'confidence': .99}


def standard_definitions():
    """Return fresh data so callers/editors can change it without shared mutation."""
    event = {'type': 'crossed', 'track_id': 'track-1', 'line_id': 'count-line',
             'run_epoch': 'example-epoch', 'frame_id': 2, 'direction': 'positive', 'label': 'product'}
    low_confidence = {**_object(50), 'classification': {'label': 'product', 'confidence': .4}}
    contact_event = {'type': 'line_contact', 'track_id': 'track-1', 'line_id': 'count-line',
                     'run_epoch': 'example-epoch', 'frame_id': 2, 'label': 'product'}
    return [
        {'id': 'application-line-crossing', 'name': '跨線事件判斷', 'purpose': 'crossing',
         'description': '可編輯的跨線判斷。接在 tracker 後方；需要依產品分類統計時，先接分類判斷。'
                        '以框中心穿過有限線段、方向與容許帶確認 crossed 事件，不累積數量。'
                        '正向為線段起點到終點的右側移至左側；預測位置、過期觀測不補算。',
         'requirements': {'requires': ['tracking'], 'provides': ['crossed_events']},
         'code': CROSSING_SOURCE,
         'params_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
             'line': {'type': 'object', 'format': 'line', 'title': '計數線',
                      'description': '儲存為 0 到 1 座標；執行時平台轉成影格像素。',
                      'properties': {name: {'type': 'number', 'minimum': 0, 'maximum': 1}
                                     for name in ('x1', 'y1', 'x2', 'y2')},
                      'required': ['x1', 'y1', 'x2', 'y2'], 'additionalProperties': False,
                      'default': {'x1': .5, 'y1': .1, 'x2': .5, 'y2': .9}},
             'line_id': {'type': 'string', 'title': '計數線識別碼', 'minLength': 1,
                         'maxLength': 120, 'default': 'count-line'},
             'direction': {'type': 'string', 'title': '方向',
                           'enum': ['positive', 'negative', 'both'], 'default': 'both'},
             'margin': {'type': 'number', 'title': '容許帶（像素）',
                        'minimum': 0, 'maximum': 1000, 'default': 2},
             'confirm_frames': {'type': 'integer', 'title': '連續確認影格',
                                'minimum': 1, 'maximum': 30, 'default': 1},
             'max_gap_seconds': {'type': 'number', 'title': '觀測逾時（秒）',
                                 'minimum': .01, 'maximum': 60, 'default': 1},
             'max_tracks': {'type': 'integer', 'title': '追蹤狀態上限',
                            'minimum': 1, 'maximum': 256, 'default': 128}}},
         'tests': [{'payload': _frame(1, [_object(70)]), 'expected': {'events': []}},
                   {'payload': _frame(2, [_object(30)]), 'expected': {'events': [event]}},
                   {'payload': _frame(3, [_object(25)]), 'expected': {'events': []}}]},
        {'id': 'application-product-count', 'name': '產品去重計數', 'purpose': 'count',
         'description': '可編輯的產品累計。接在跨線事件後方，依 run_epoch、track_id、line_id 去重，'
                        '輸出 total 與 by_class 快照，保留 UNKNOWN。每個追蹤身份在同一條線只算一次；'
                        '到容量上限會停止並顯示錯誤，不刪除舊身份偷偷重算。新 Session 重設累計。',
         'requirements': {'requires': ['crossed_events'], 'provides': ['count_metrics']},
         'code': COUNT_SOURCE,
         'params_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
             'max_keys': {'type': 'integer', 'title': '已計數身份上限',
                          'minimum': 1, 'maximum': 4096, 'default': 512}}},
         'tests': [{'payload': _frame(1, events=[event]),
                    'expected': {'metrics': {'total': 1, 'by_class': {'product': 1}}}},
                   {'payload': _frame(2, events=[event]),
                    'expected': {'metrics': {'total': 1, 'by_class': {'product': 1}}}},
                   {'payload': _frame(3),
                    'expected': {'metrics': {'total': 1, 'by_class': {'product': 1}}}}]},
        {'id': 'application-classification-decision', 'name': '產品分類判斷', 'purpose': 'classification',
         'description': '可編輯的分類門檻與分流。接在 classifier 後方；routes 請設定實際模型的產品類別，'
                        '可加上 thresholds 個別門檻。沒有對應路由、信心不足或沒有預測時，'
                        '標為 UNKNOWN / REVIEW；保留模型原始結果。需要分類計數時接在跨線前方。',
         'requirements': {'requires': ['classification'], 'provides': ['decisions']},
         'code': CLASSIFICATION_SOURCE,
         'params_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
             'routes': {'type': 'object', 'title': '產品類別 → 路由', 'default': {},
                        'description': '使用目前分類模型的實際類別名稱，值為分流名稱。'},
             'thresholds': {'type': 'object', 'title': '各類別信心門檻', 'default': {}},
             'default_threshold': {'type': 'number', 'title': '預設信心門檻',
                                   'minimum': 0, 'maximum': 1, 'default': .8}}},
         'output_schema': {'type': 'object', 'required': ['objects'],
                           'properties': {'objects': {'type': 'array', 'items': {'type': 'object'}}}},
         'tests': [{'payload': _frame(1), 'expected': {'outputs': {'objects': []}}},
                   {'payload': _frame(2, [low_confidence]),
                    'expected': {'outputs': {'objects': [{**low_confidence,
                        'decision_label': 'UNKNOWN', 'route': 'REVIEW'}]}}}]},
        {'id': 'application-line-contact-count', 'name': '碰線計數', 'purpose': 'generic',
         'description': '在畫面調整計數線的位置與長度，物件偵測框碰到有限線段就加一，不分方向。'
                        '接在物件追蹤後方；若需要依分類統計，先接產品分類判斷。'
                        '同一追蹤身份在同一條線只計算一次；停在線上或離開後再次碰線不重複。'
                        '只計算實際觀測到的碰線，預測框、線段延長線或兩影格間跳過線都不補算。'
                        '輸出總數與各類別數量，保留 UNKNOWN；重新開始檢測會重設。'
                        '達到記錄上限會停止並顯示錯誤，不會刪除舊身份重算。',
         'requirements': {'requires': ['tracking'], 'provides': ['count_metrics']},
         'code': CONTACT_COUNT_SOURCE,
         'params_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
             'line': {'type': 'object', 'format': 'line', 'title': '計數線',
                      'description': '拖曳設定線段位置與長度；偵測框碰到線即計數，不分方向。',
                      'properties': {name: {'type': 'number', 'minimum': 0, 'maximum': 1}
                                     for name in ('x1', 'y1', 'x2', 'y2')},
                      'required': ['x1', 'y1', 'x2', 'y2'], 'additionalProperties': False,
                      'default': {'x1': .5, 'y1': .1, 'x2': .5, 'y2': .9}},
             'line_id': {'type': 'string', 'title': '計數線名稱', 'minLength': 1,
                         'maxLength': 120, 'default': 'count-line'},
             'max_keys': {'type': 'integer', 'title': '最多記錄產品數量',
                          'minimum': 1, 'maximum': 4096, 'default': 512}}},
         'tests': [{'payload': _frame(1, [_object(40)]),
                    'expected': {'events': [], 'metrics': {'total': 0, 'by_class': {}}}},
                   {'payload': _frame(2, [_object(46)]),
                    'expected': {'events': [contact_event],
                                 'metrics': {'total': 1, 'by_class': {'product': 1}}}},
                   {'payload': _frame(3, [_object(46)]),
                    'expected': {'events': [], 'metrics': {'total': 1, 'by_class': {'product': 1}}}},
                   {'payload': _frame(4, [_object(70)]),
                    'expected': {'events': [], 'metrics': {'total': 1, 'by_class': {'product': 1}}}},
                   {'payload': _frame(5, [_object(50)]),
                    'expected': {'events': [], 'metrics': {'total': 1, 'by_class': {'product': 1}}}}]},
    ]


def seed_definitions(connection):
    from .custom_nodes import validate_definition

    for raw in standard_definitions():
        definition = validate_definition({**raw, 'version': 1, 'created_at': time.time(),
            'origin': 'manual', 'initial_state': {},
            'provenance': {'kind': 'bundled', 'library': 'application-building-blocks-v1'}})
        # An existing library ID, including user-created versions, always wins.
        connection.execute('''INSERT OR IGNORE INTO custom_node_versions(id,version,body)
            SELECT ?,1,? WHERE NOT EXISTS(SELECT 1 FROM custom_node_versions WHERE id=?)''',
            (definition['id'], json.dumps(definition, ensure_ascii=False), definition['id']))
