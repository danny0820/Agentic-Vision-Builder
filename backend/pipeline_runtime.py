"""Ordered inference graphs, frame transactions, and object identity.

The runtime supplies model/crop/tracking primitives. Application decisions live
in user-authored custom nodes; it contains no product-counting business rules.
"""
import copy
import hashlib
import json
import math
import time
import uuid

import cv2
import numpy as np

from . import supervised

KINDS = {'input', 'detection_roi', 'detector', 'tracker', 'object_crop', 'preprocess',
         'classifier', 'custom_logic', 'result'}
MAX_OBJECTS = 500
MAX_STATE_BYTES = 4 * 1024 * 1024


def json_copy(value, limit=MAX_STATE_BYTES):
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if len(encoded.encode('utf-8')) > limit:
        raise ValueError('流程資料超過大小限制，請在自訂邏輯中清理過期狀態')
    return json.loads(encoded)


def number(params, name, default, minimum, maximum, integer=False):
    value = params.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} 必須是有限數字')
    if not minimum <= value <= maximum or (integer and int(value) != value):
        raise ValueError(f'{name} 必須介於 {minimum} 與 {maximum}')
    return int(value) if integer else float(value)


def detection_roi(params):
    """Validate a rectangle in original-frame normalized coordinates."""
    roi = params.get('roi', {'x': 0., 'y': 0., 'w': 1., 'h': 1.})
    if not isinstance(roi, dict) or set(roi) != {'x', 'y', 'w', 'h'}:
        raise ValueError('檢測 ROI 需要 x、y、w、h 四個範圍值')
    try:
        roi = {name: number(roi, name, None, 0, 1) for name in ('x', 'y', 'w', 'h')}
    except ValueError as error:
        raise ValueError(f'檢測 ROI：{error}') from error
    if roi['w'] <= 0 or roi['h'] <= 0:
        raise ValueError('檢測 ROI 的寬度與高度必須大於 0')
    if (roi['x'] >= 1 or roi['y'] >= 1
            or roi['x'] + roi['w'] > 1 + 1.e-9
            or roi['y'] + roi['h'] > 1 + 1.e-9):
        raise ValueError('檢測 ROI 不可超出畫面範圍')
    return roi


def detection_roi_bounds(params, width, height):
    """Snap the selected region outwards to whole pixels, at least one pixel."""
    roi = detection_roi(params)
    # Decimal edges such as (.1 + .2) * 100 must not admit an extra pixel.
    epsilon = 1.e-9
    left = min(width - 1, math.floor(roi['x'] * width + epsilon))
    top = min(height - 1, math.floor(roi['y'] * height + epsilon))
    right = min(width, max(left + 1, math.ceil((roi['x'] + roi['w']) * width - epsilon)))
    bottom = min(height, max(top + 1, math.ceil((roi['y'] + roi['h']) * height - epsilon)))
    return [left, top, right, bottom]


def validate_graph(flow):
    nodes, edges = flow.get('nodes', []), flow.get('edges', [])
    if not 2 <= len(nodes) <= 40 or len(edges) > 80:
        raise ValueError('流程需要 2 至 40 個節點')
    lookup = {}
    for node in nodes:
        identifier = node.get('id')
        if not isinstance(identifier, str) or not identifier or len(identifier) > 128 or identifier in lookup:
            raise ValueError('節點 id 必須唯一且非空')
        data = node.get('data', {})
        if data.get('kind') not in KINDS or not isinstance(data.get('params', {}), dict):
            raise ValueError('不支援的節點種類或參數格式')
        lookup[identifier] = node
    incoming, outgoing, edge_ids = {}, {}, set()
    for edge in edges:
        source, target = edge.get('source'), edge.get('target')
        if source not in lookup or target not in lookup or source == target:
            raise ValueError('連線端點不存在或形成循環')
        if edge.get('id') in edge_ids or source in outgoing or target in incoming:
            raise ValueError('目前檢測流程使用線性連線，不支援分支或合流')
        edge_ids.add(edge.get('id'))
        outgoing[source], incoming[target] = target, source
    inputs = [n for n in nodes if n['data']['kind'] == 'input']
    results = [n for n in nodes if n['data']['kind'] == 'result']
    if len(inputs) != 1 or len(results) != 1:
        raise ValueError('流程必須有一個影像輸入與一個結果節點')
    if inputs[0]['id'] in incoming or results[0]['id'] in outgoing:
        raise ValueError('輸入必須在開頭，結果必須在結尾')
    order, seen, current = [], set(), inputs[0]['id']
    while current is not None:
        if current in seen:
            raise ValueError('流程不可包含循環')
        seen.add(current)
        order.append(lookup[current])
        current = outgoing.get(current)
    if len(order) != len(nodes) or order[-1]['id'] != results[0]['id']:
        raise ValueError('所有節點必須連接成從輸入至結果的完整線性流程')
    detected = cropped = tracked = has_roi = image_processed = False
    for node in order:
        kind, params = node['data']['kind'], node['data'].get('params', {})
        if kind == 'detection_roi':
            if has_roi or detected or image_processed:
                raise ValueError('每條流程使用一個檢測 ROI，且必須放在前處理、偵測與分類之前')
            detection_roi(params)
            has_roi = True
        elif kind == 'detector':
            if detected or tracked or cropped:
                raise ValueError('此版本每條線性流程支援一個產品偵測器')
            detected = True
            number(params, 'confidence', .25, 0, 1)
            number(params, 'iou', .7, 0, 1)
        elif kind == 'tracker':
            if not detected or tracked:
                raise ValueError('追蹤節點需要上游偵測結果，每條流程使用一個追蹤器')
            tracked = True
            number(params, 'max_missed', 8, 0, 300, integer=True)
            number(params, 'iou_threshold', .1, 0, 1)
            number(params, 'max_distance', .15, 0, 1)
        elif kind == 'object_crop':
            if not detected or cropped:
                raise ValueError('逐件裁切需要上游偵測結果，不可重複裁切')
            cropped = True
            number(params, 'padding', 0, 0, 1)
        elif kind == 'classifier':
            if has_roi and not detected:
                raise ValueError('檢測 ROI 後須先偵測物件，再逐件裁切與分類')
            if detected and not cropped:
                raise ValueError('偵測後分類需要先加入逐件裁切節點')
            image_processed = True
        elif kind == 'preprocess':
            if detected and not cropped:
                raise ValueError('偵測後的前處理需要先加入逐件裁切節點')
            number(params, 'size', 224, 16, 2048, integer=True)
            image_processed = True
    if has_roi and not detected:
        raise ValueError('檢測 ROI 需要連接下游物件偵測節點')
    return order


def _iou(a, b):
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / area if area > 0 else 0.


def track_objects(objects, state, params, width, height):
    """Greedy IoU/distance associations, bounded history, no predicted objects.

    IDs are never reused within a run. Occlusion and crossing objects can still
    cause ID switches; this is deliberately not a re-identification model.
    """
    tracks = state.setdefault('tracks', {})
    next_id = state.get('next_id', 1)
    max_missed = number(params, 'max_missed', 8, 0, 300, integer=True)
    threshold = number(params, 'iou_threshold', .1, 0, 1)
    distance_limit = number(params, 'max_distance', .15, 0, 1)
    candidates = []
    for track_id, track in tracks.items():
        track['missed'] += 1
        a = track['bbox']
        for index, obj in enumerate(objects):
            if track['label'] != obj['label']:
                continue
            b = obj['bbox']
            overlap = _iou(a, b)
            distance = math.hypot((a[0]+a[2]-b[0]-b[2])/2, (a[1]+a[3]-b[1]-b[3])/2) / max(1., math.hypot(width, height))
            if overlap >= threshold or distance <= distance_limit:
                candidates.append((-(overlap + max(0., 1.-distance/max(distance_limit, 1.e-9)) * .25), int(track_id), index))
    matched_tracks, matched_objects = set(), set()
    associations = {}
    for _, track_id, index in sorted(candidates):
        key = str(track_id)
        if key in matched_tracks or index in matched_objects:
            continue
        matched_tracks.add(key)
        matched_objects.add(index)
        associations[index] = key
    for index, obj in enumerate(objects):
        key = associations.get(index)
        if key is None:
            key = str(next_id)
            next_id += 1
        previous = tracks.get(key, {})
        tracks[key] = {'bbox': obj['bbox'][:], 'label': obj['label'], 'missed': 0,
                       'hits': previous.get('hits', 0)+1}
        obj.update(track_id=key, observed=True, track_hits=tracks[key]['hits'])
    state['tracks'] = {key: track for key, track in tracks.items() if track['missed'] <= max_missed}
    if len(state['tracks']) > MAX_OBJECTS * 2:
        # Retain recent observations deterministically without recycling IDs.
        keep = sorted(state['tracks'], key=lambda key: (state['tracks'][key]['missed'], -int(key)))[:MAX_OBJECTS * 2]
        state['tracks'] = {key: state['tracks'][key] for key in keep}
    state['next_id'] = next_id


def pixel_params(params, schema, width, height):
    # Share defaults and line semantics with the editor's sequential test API.
    from .custom_runner import pixel_params as resolve_params
    return resolve_params(params, schema, {'width': width, 'height': height})


class PipelineExecutor:
    def __init__(self, flow, resources, runner=None, session_id=None, run_epoch=None, stop_event=None):
        self.flow = copy.deepcopy(flow)
        self.order = validate_graph(self.flow)
        self.resources = resources
        self.models = {}
        self.session_id = session_id or uuid.uuid4().hex
        self.run_epoch = run_epoch or uuid.uuid4().hex
        self.runner = runner
        self.stop_event = stop_event
        self.states = {}
        self.last_result = None
        self.last_signature = None
        self.closed = False
        for node in self.order:
            if node['data']['kind'] == 'custom_logic':
                definition = node['data'].get('definition_snapshot')
                if definition is None:
                    raise ValueError('自訂節點缺少已保存的程式版本')
                self.states[node['id']] = copy.deepcopy(definition.get('initial_state', {}))
                if self.runner is None:
                    from .custom_runner import CustomRunner
                    self.runner = CustomRunner()

    def close(self):
        self.closed = True
        if self.runner is not None:
            self.runner.close()

    def warmup(self):
        for node in self.order:
            self._check_cancel()
            kind = node['data']['kind']
            if kind in ('detector', 'classifier'):
                resource = self.resources[node['id']]
                config = resource['config']
                self.models[node['id']] = supervised.load_model(kind, resource['model_path'], config.get('device', 'cpu'))

    def _check_cancel(self):
        if self.stop_event is not None and self.stop_event.is_set():
            raise InterruptedError('已停止即時檢測')

    def process(self, image, frame_id, timestamp=None, source='camera'):
        self._check_cancel()
        if self.closed:
            raise ValueError('流程執行器已停止')
        if not isinstance(frame_id, int) or isinstance(frame_id, bool) or frame_id < 0:
            raise ValueError('frame_id 必須是非負整數')
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            raise ValueError('影像格式必須是非空 BGR 影像')
        timestamp = time.time() if timestamp is None else timestamp
        if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
            raise ValueError('影像時間必須是有限數字')
        signature = hashlib.sha256(image.tobytes()).hexdigest()
        if self.last_result is not None:
            previous_id = self.last_result['frame']['frame_id']
            if frame_id == previous_id:
                if signature != self.last_signature:
                    raise ValueError('同一 frame_id 不可重用於不同影像')
                return copy.deepcopy(self.last_result)
            if frame_id < previous_id:
                raise ValueError('影格必須按順序執行')
        height, width = image.shape[:2]
        payload = {'frame': {'session_id': self.session_id, 'run_epoch': self.run_epoch,
                             'frame_id': frame_id, 'timestamp': timestamp, 'width': width,
                             'height': height, 'source': source},
                   'objects': [], 'events': [], 'outputs': {}, 'metrics': {}}
        states = copy.deepcopy(self.states)
        current = image
        image_bounds = [0, 0, width, height]
        crops = None
        timings = {}
        for node in self.order:
            self._check_cancel()
            started = time.monotonic()
            identifier, data = node['id'], node['data']
            kind, params = data['kind'], data.get('params', {})
            if kind == 'detection_roi':
                image_bounds = detection_roi_bounds(params, width, height)
                left, top, right, bottom = image_bounds
                current = image[top:bottom, left:right].copy()
                payload['outputs'][identifier] = {'roi': detection_roi(params), 'bbox': image_bounds[:]}
            elif kind == 'preprocess':
                size = number(params, 'size', 224, 16, 2048, integer=True)
                if crops is None:
                    current = cv2.resize(current, (size, size), interpolation=cv2.INTER_AREA)
                else:
                    crops = {key: cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA) for key, crop in crops.items()}
                payload['outputs'][identifier] = {'size': size, 'object_count': len(crops) if crops is not None else 1}
            elif kind == 'detector':
                resource = self.resources.get(identifier)
                if resource is None:
                    raise ValueError('偵測節點尚未綁定可用模型')
                config = resource['config']
                prediction = supervised.predict(kind, current, config['size'], resource['model_path'],
                                                config.get('device', 'cpu'), iou=params.get('iou', .7),
                                                **({'loaded_model': self.models[identifier]} if identifier in self.models else {}))
                raw_height, raw_width = current.shape[:2]
                left, top, right, bottom = image_bounds
                scale_x, scale_y = (right-left)/raw_width, (bottom-top)/raw_height
                objects = []
                for index, detection in enumerate(prediction['detections']):
                    confidence = float(detection['confidence'])
                    if not math.isfinite(confidence) or confidence < params.get('confidence', .25):
                        continue
                    a, b, c, d = [float(v) for v in detection['bbox']]
                    if not all(math.isfinite(value) for value in (a, b, c, d)):
                        continue
                    box = [max(left, min(right, left + a * scale_x)), max(top, min(bottom, top + b * scale_y)),
                           max(left, min(right, left + c * scale_x)), max(top, min(bottom, top + d * scale_y))]
                    if box[2] <= box[0] or box[3] <= box[1]:
                        continue
                    objects.append({'object_id': f'{frame_id}:{index}', 'observed': True, 'bbox': box,
                                    'confidence': confidence, 'label': detection['name']})
                if len(objects) > MAX_OBJECTS:
                    raise ValueError(f'每張影格最多支援 {MAX_OBJECTS} 個物件；請調整偵測條件')
                payload['objects'] = objects
                payload['outputs'][identifier] = {'detections': copy.deepcopy(objects)}
            elif kind == 'tracker':
                track_objects(payload['objects'], states.setdefault(identifier, {}), params, width, height)
                payload['outputs'][identifier] = {'objects': copy.deepcopy(payload['objects'])}
            elif kind == 'object_crop':
                crops = {}
                padding = number(params, 'padding', 0, 0, 1)
                for obj in payload['objects']:
                    self._check_cancel()
                    x1, y1, x2, y2 = obj['bbox']
                    px, py = (x2-x1) * padding, (y2-y1) * padding
                    bounds = [max(0, math.floor(x1-px)), max(0, math.floor(y1-py)),
                              min(width, math.ceil(x2+px)), min(height, math.ceil(y2+py))]
                    left, top, right, bottom = bounds
                    crops[obj['object_id']] = image[top:bottom, left:right].copy()
                    obj['crop_bbox'] = bounds
                payload['outputs'][identifier] = {'object_count': len(crops)}
            elif kind == 'classifier':
                resource = self.resources.get(identifier)
                if resource is None:
                    raise ValueError('分類節點尚未綁定可用模型')
                config = resource['config']
                if crops is None:
                    payload['objects'] = [{'object_id': f'{frame_id}:frame', 'observed': True,
                                           'bbox': [0., 0., float(width), float(height)],
                                           'confidence': 1., 'label': 'frame'}]
                    batch = {payload['objects'][0]['object_id']: current}
                else:
                    batch = crops
                for obj in payload['objects']:
                    self._check_cancel()
                    crop = batch.get(obj['object_id'])
                    if crop is None:
                        raise ValueError('分類物件缺少相對應的裁切影像')
                    prediction = supervised.predict(kind, crop, config['size'], resource['model_path'], config.get('device', 'cpu'),
                                                    **({'loaded_model': self.models[identifier]} if identifier in self.models else {}))
                    classes = prediction['classes']
                    if not classes:
                        raise ValueError('分類模型沒有回傳類別')
                    best = max(classes, key=lambda item: item['confidence'])
                    obj['classification'] = {'label': best['name'], 'confidence': best['confidence'], 'classes': classes}
                payload['outputs'][identifier] = {'objects': copy.deepcopy(payload['objects'])}
            elif kind == 'custom_logic':
                definition = data['definition_snapshot']
                custom_params = pixel_params(params, definition.get('params_schema', {}), width, height)
                result = self.runner.run(definition, json_copy(payload), copy.deepcopy(states[identifier]), custom_params)
                if not isinstance(result, dict) or not all(isinstance(result.get(k), t) for k, t in
                                                          [('outputs', dict), ('state', dict), ('events', list), ('metrics', dict)]):
                    raise ValueError('自訂節點必須回傳 outputs/state/events/metrics')
                result = json_copy(result)
                if len(result['events']) > 1000 or any(not isinstance(event, dict) for event in result['events']):
                    raise ValueError('自訂節點事件格式錯誤或超過限制')
                states[identifier] = result['state']
                payload['outputs'][identifier] = result['outputs']
                payload['metrics'][identifier] = result['metrics']
                payload['events'].extend({**event, 'node_id': identifier, 'frame_id': frame_id,
                                          'run_epoch': self.run_epoch} for event in result['events'])
                if 'objects' in result['outputs']:
                    proposed = result['outputs']['objects']
                    original = {obj['object_id']: obj for obj in payload['objects']}
                    if not isinstance(proposed, list) or len(proposed) > MAX_OBJECTS:
                        raise ValueError('outputs.objects 必須是物件陣列')
                    updated, seen = [], set()
                    for obj in proposed:
                        key = obj.get('object_id') if isinstance(obj, dict) else None
                        if key not in original or key in seen:
                            raise ValueError('自訂物件必須保留唯一且存在的 object_id')
                        seen.add(key)
                        preserved = {k: original[key][k] for k in ('object_id', 'bbox', 'track_id', 'observed', 'classification') if k in original[key]}
                        updated.append({**original[key], **obj, **preserved})
                    payload['objects'] = updated
            timings[identifier] = round((time.monotonic()-started)*1000, 3)
        payload['node_timings_ms'] = timings
        # Commit all state and outputs together, only after every node succeeds.
        states = json_copy(states)
        payload = json_copy(payload)
        self._check_cancel()
        self.states, self.last_result, self.last_signature = states, payload, signature
        return copy.deepcopy(payload)
