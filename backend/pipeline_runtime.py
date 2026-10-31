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

from . import supervised, vision
from .contracts import Project, validate_flow

KINDS = {'input', 'detection_roi', 'detector', 'tracker', 'object_crop', 'preprocess',
         'classifier', 'custom_logic', 'result'}
MAX_OBJECTS = 500
MAX_STATE_BYTES = 4 * 1024 * 1024
NATIVE_PARAMS = {
    'input': set(), 'result': set(), 'classifier': set(),
    'detection_roi': {'roi'}, 'detector': {'confidence', 'iou', 'class_agnostic_nms'},
    'tracker': {'max_missed', 'iou_threshold', 'max_distance', 'class_agnostic'},
    'object_crop': {'padding'}, 'preprocess': {'size'},
}


def capabilities(definition):
    """Shared capability contract, including legacy purpose-only definitions."""
    purpose = definition.get('purpose', definition.get('generation_purpose', 'generic'))
    known = {
        'crossing': {'requires': ['tracking'], 'provides': ['crossed_events']},
        'count': {'requires': ['crossed_events'], 'provides': ['count_metrics']},
        'classification': {'requires': ['classification'], 'provides': ['decisions']},
    }
    requirements = definition.get('requirements', known.get(purpose, {}))
    if not isinstance(requirements, dict) or any(
        not isinstance(requirements.get(key, []), list) or any(
            not isinstance(item, str) for item in requirements.get(key, []))
        for key in ('requires', 'provides')
    ):
        raise ValueError('自訂節點的上游能力說明格式不正確')
    return {'purpose': purpose, 'requirements': requirements}


def validate_capabilities(order, definitions=None):
    """Apply the same dependency/line checks to Agent drafts, saves and execution."""
    from .custom_runner import params_with_defaults

    available, line_ids = set(), set()
    for node in order:
        data = node['data']
        kind = data['kind']
        if kind == 'detector':
            available.difference_update({'classification', 'decisions'})
        elif kind == 'tracker':
            available.add('tracking')
        elif kind == 'classifier':
            available.add('classification')
            available.discard('decisions')
        elif kind == 'custom_logic':
            definition = (definitions or {}).get(node['id'], data.get('definition_snapshot'))
            if definition is None:
                raise ValueError('自訂節點缺少已保存的程式版本')
            requirements = capabilities(definition)['requirements']
            missing = set(requirements.get('requires', [])) - available
            if missing:
                raise ValueError(f'{definition["name"]} 缺少上游能力：{", ".join(sorted(missing))}')
            available.update(requirements.get('provides', []))
            params = params_with_defaults(data.get('params', {}), definition['params_schema'])
            if 'line_id' in params and any(
                value.get('type') == 'line' or value.get('format') == 'line'
                for value in definition['params_schema'].get('properties', {}).values()
            ):
                if params['line_id'] in line_ids:
                    raise ValueError('每個計數線節點必須使用唯一 line_id 識別碼')
                line_ids.add(params['line_id'])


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
        raise ValueError('檢測 ROI 需要 x、y、w、h 四個 0–1 範圍值，例如 {"x": 0, "y": 0, "w": 1, "h": 1}')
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
        kind, params = data['kind'], data.get('params', {})
        unknown = set(params) - NATIVE_PARAMS[kind] if kind in NATIVE_PARAMS else set()
        if unknown:
            raise ValueError(f'{kind} 含不支援的參數：{", ".join(sorted(unknown))}'
                             f'（可用參數：{", ".join(sorted(NATIVE_PARAMS[kind])) or "無"}）')
        for name in ('class_agnostic_nms', 'class_agnostic'):
            if name in params and not isinstance(params[name], bool):
                raise ValueError(f'{name} 必須是 boolean')
        if kind not in ('detector', 'classifier') and (data.get('artifact_id') or data.get('version_id')):
            raise ValueError('只有 detector／classifier 可綁定模型')
        if kind != 'custom_logic' and (data.get('definition_id') or data.get('definition_version')):
            raise ValueError('只有 custom_logic 可引用自訂定義')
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
    if all(node['data'].get('definition_snapshot') is not None
           for node in order if node['data']['kind'] == 'custom_logic'):
        validate_capabilities(order)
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
            if not params.get('class_agnostic', False) and track['label'] != obj['label']:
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


def suppress_overlaps(objects, threshold):
    """Opt-in class-agnostic NMS; highest-confidence observed box wins."""
    kept = []
    for obj in sorted(objects, key=lambda item: -item['confidence']):
        if not any(_iou(obj['bbox'], previous['bbox']) > threshold for previous in kept):
            kept.append(obj)
    return kept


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
        self.recipes = {key: Project.model_validate(resource['recipe'])
                        for key, resource in resources.items() if resource.get('recipe')}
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
                self.models[node['id']] = supervised.load_model(kind, resource['model_path'], config.get('device'))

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
        digest = hashlib.sha256(json.dumps([image.shape, image.dtype.str]).encode())
        digest.update(image.tobytes())
        signature = digest.hexdigest()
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
        roi_bounds = [0, 0, width, height]
        crops = None
        timings = {}
        for node in self.order:
            self._check_cancel()
            started = time.monotonic()
            identifier, data = node['id'], node['data']
            kind, params = data['kind'], data.get('params', {})
            if kind == 'detection_roi':
                roi_bounds = detection_roi_bounds(params, width, height)
                payload['outputs'][identifier] = {'roi': detection_roi(params), 'bbox': roi_bounds[:]}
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
                recipe = self.recipes.get(identifier)
                recipe_nodes = validate_flow(recipe.workflow) if recipe is not None else []
                frozen_iou = next((node.data.iou for node in recipe_nodes if node.data.kind == 'detector'), .7)
                inference_iou = params.get('iou', frozen_iou)
                # The model always sees the full frame; ROIs only select which boxes are kept.
                prepared, offset = (vision.prepare_image(recipe, current, resource.get('golden'), full_frame=True)
                                    if recipe is not None else (current, (0, 0)))
                prediction = supervised.predict(kind, prepared, config['size'], resource['model_path'],
                                                config.get('device'), iou=inference_iou,
                                                **({'loaded_model': self.models[identifier]} if identifier in self.models else {}))
                rule_nodes = recipe_nodes if data.get('version_id') else []
                for rule in rule_nodes:
                    if rule.data.kind == 'detection_filter':
                        prediction = vision.apply_quality(prediction, rule)
                raw_height, raw_width = current.shape[:2]
                scale_x, scale_y = width/raw_width, height/raw_height
                region = list(roi_bounds)
                recipe_roi = vision.detector_roi(recipe, prepared) if recipe is not None else None
                if recipe_roi is not None:
                    # A version trained with an ROI also limits the kept boxes (intersection).
                    region = [max(region[0], (recipe_roi[0] + offset[0]) * scale_x),
                              max(region[1], (recipe_roi[1] + offset[1]) * scale_y),
                              min(region[2], (recipe_roi[2] + offset[0]) * scale_x),
                              min(region[3], (recipe_roi[3] + offset[1]) * scale_y)]
                left, top, right, bottom = region
                objects = []
                for index, detection in enumerate(prediction['detections']):
                    confidence = float(detection['confidence'])
                    if not math.isfinite(confidence) or confidence < params.get('confidence', 0 if data.get('version_id') else .25):
                        continue
                    a, b, c, d = [float(v) for v in detection['bbox']]
                    if not all(math.isfinite(value) for value in (a, b, c, d)):
                        continue
                    box = [max(0, min(width, (a + offset[0]) * scale_x)),
                           max(0, min(height, (b + offset[1]) * scale_y)),
                           max(0, min(width, (c + offset[0]) * scale_x)),
                           max(0, min(height, (d + offset[1]) * scale_y))]
                    if box[2] <= box[0] or box[3] <= box[1]:
                        continue
                    if box[0] < left or box[1] < top or box[2] > right or box[3] > bottom:
                        continue
                    objects.append({'object_id': f'{frame_id}:{index}', 'observed': True, 'bbox': box,
                                    'confidence': confidence, 'label': detection['name']})
                if params.get('class_agnostic_nms', False):
                    objects = suppress_overlaps(objects, inference_iou)
                if len(objects) > MAX_OBJECTS:
                    raise ValueError(f'每張影格最多支援 {MAX_OBJECTS} 個物件；請調整偵測條件')
                payload['objects'] = objects
                payload['outputs'][identifier] = {'detections': copy.deepcopy(objects)}
                if recipe_roi is not None:
                    payload['outputs'][identifier]['roi_bbox'] = region
                for rule in rule_nodes:
                    if rule.data.kind == 'detection_decision':
                        quality = vision.apply_quality({'detections': objects}, rule)
                        payload['outputs'][identifier].update({key: value for key, value in quality.items()
                                                                if key != 'detections'})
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
                    recipe = self.recipes.get(identifier)
                    if recipe is not None:
                        crop, _ = vision.prepare_image(recipe, crop, resource.get('golden'))
                    prediction = supervised.predict(kind, crop, config['size'], resource['model_path'], config.get('device'),
                                                    **({'loaded_model': self.models[identifier]} if identifier in self.models else {}))
                    classes = prediction['classes']
                    if not classes:
                        raise ValueError('分類模型沒有回傳類別')
                    best = max(classes, key=lambda item: item['confidence'])
                    obj['classification'] = {'label': best['name'], 'confidence': best['confidence'], 'classes': classes}
                    if recipe is not None and data.get('version_id'):
                        for rule in validate_flow(recipe.workflow):
                            if rule.data.kind == 'classification_decision':
                                quality = vision.apply_quality(prediction, rule)
                                obj['classification'].update({key: value for key, value in quality.items()
                                                              if key != 'classes'})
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
