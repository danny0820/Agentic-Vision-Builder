"""Independent acceptance inputs for generated nodes, never application templates."""

import copy


class ProbeConfiguration(ValueError):
    """Valid schemas/configuration can exclude a standardized acceptance probe."""


def frame_payload(index=1, objects=None, events=None):
    return {'frame': {'session_id': 'acceptance', 'run_epoch': 'epoch-one',
                      'frame_id': index, 'timestamp': index / 10,
                      'width': 100, 'height': 100, 'source': 'acceptance'},
            'objects': objects or [], 'events': events or [], 'outputs': {}, 'metrics': {}}


def observed(x, y=50, reliable=True):
    # The tracker gives string track_ids, like every probe here.
    return {'object_id': 'object-7', 'track_id': 'track-7', 'observed': reliable,
            'bbox': [x - 4, y - 4, x + 4, y + 4], 'label': 'part', 'confidence': .99}


def _defaults(definition):
    return {key: copy.deepcopy(value['default']) for key, value in
            definition.get('params_schema', {}).get('properties', {}).items()
            if 'default' in value}


def _object_outputs(payload, result):
    proposed = result['outputs'].get('objects')
    if proposed is None:
        return
    if not isinstance(proposed, list):
        raise ValueError('outputs.objects 必須是物件陣列')
    original = {item['object_id']: item for item in payload['objects']}
    seen = set()
    for item in proposed:
        identity = item.get('object_id') if isinstance(item, dict) else None
        if not isinstance(identity, str) or identity not in original or identity in seen:
            raise ValueError('outputs.objects 的 object_id 必須唯一且來自輸入，不能杜撰身份')
        seen.add(identity)
        for key in ('bbox', 'track_id', 'observed', 'label', 'confidence', 'classification'):
            if key in item and item[key] != original[identity].get(key):
                raise ValueError(f'outputs.objects 不可覆寫原始 {key}；請增加 decision_label/route 等欄位')


def _classification_specs(params, schema):
    from .custom_runner import check_schema

    settings = copy.deepcopy(params)
    if not settings.get('routes'):
        settings.update(default_threshold=.8, thresholds={'A': .9, 'B': .7},
                        routes={'A': 'lane-a', 'B': 'lane-b', 'D': 'lane-d'})
    try:
        check_schema(settings, schema, 'params')
    except ValueError as exc:
        raise ProbeConfiguration('分類驗收需要符合 schema 的 routes/thresholds/default_threshold 預設設定；'
                                 '請先設定實際產品的對應，不會用 A/B/D 覆寫封閉的類別 schema') from exc
    routes = settings.get('routes', {})
    thresholds = settings.get('thresholds', {})
    default = settings.get('default_threshold', .8)
    if not isinstance(routes, dict) or not routes or not isinstance(thresholds, dict):
        raise ProbeConfiguration('分類驗收需要至少一個 routes 產品對應及 thresholds 物件')
    if not isinstance(default, (int, float)) or isinstance(default, bool) or not 0 <= default <= 1:
        raise ProbeConfiguration('default_threshold 預設值必須是 0 到 1 的數字')
    if not any(thresholds.get(label, default) != default for label in routes):
        threshold_schema = schema.get('properties', {}).get('thresholds', {})
        for label in list(routes)[:8]:
            field = threshold_schema.get('properties', {}).get(label, {})
            values = [.9, .7, .5, .1, 0., 1.] + field.get('enum', [])[:16]
            if 'minimum' in field:
                values.append(field['minimum'])
            if 'maximum' in field:
                values.append(field['maximum'])
            for value in values:
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1 or value == default:
                    continue
                candidate = {**settings, 'thresholds': {**thresholds, label: value}}
                try:
                    check_schema(candidate, schema, 'params')
                except ValueError:
                    continue
                settings = candidate
                thresholds = settings['thresholds']
                break
            if thresholds.get(label, default) != default:
                break
    labels = list(routes)
    first, second = labels[0], labels[min(1, len(labels) - 1)]
    third = next((label for label in labels if label not in thresholds), first)
    a, b, d = [thresholds.get(label, default) for label in (first, second, third)]
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1
           for value in (a, b, d)):
        raise ProbeConfiguration('分類門檻預設值必須是 0 到 1 的數字')
    unknown = '__unmapped_product__'
    while unknown in routes:
        unknown += '_'
    specs = [(first, a + (1-a)/2, first, routes[first]),
             (second, b/2 if b > 0 else -.1, 'UNKNOWN', 'REVIEW'),
             (unknown, .99, 'UNKNOWN', 'REVIEW'), (first, a, first, routes[first]),
             (third, d, third, routes[third]),
             (third, d/2 if d > 0 else -.1, 'UNKNOWN', 'REVIEW'),
             (first, None, 'UNKNOWN', 'REVIEW'), (first, True, 'UNKNOWN', 'REVIEW'),
             (first, 1.2, 'UNKNOWN', 'REVIEW'), (second, b, second, routes[second])]
    distinct = False
    for label in labels:
        threshold = thresholds.get(label, default)
        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not 0 <= threshold <= 1:
            raise ProbeConfiguration('分類門檻預設值必須是 0 到 1 的數字')
        if threshold != default:
            distinct = True
            accepted = threshold < default
            specs.append((label, (threshold + default)/2, label if accepted else 'UNKNOWN',
                          routes[label] if accepted else 'REVIEW'))
            break
    return settings, specs, distinct


def _capacity_setting(params, schema, name):
    """Choose a small valid setting; do not weaken or bypass declared schemas."""
    from .custom_runner import check_schema

    for size in range(1, 129):
        candidate = {**params, name: size}
        try:
            check_schema(candidate, schema, 'params', pixel_lines=True)
        except ValueError:
            continue
        return candidate, size
    raise ProbeConfiguration(f'{name} schema 不允許 1..128 的有限容量測試；'
                             '尚未驗收此容量邏輯，請用符合該 schema 的資料另外測試')


def check_generated_definition(definition, purpose='generic', sample=None):
    """Exercise ABI and declared decision semantics independently of LLM tests."""
    from .custom_runner import CustomRunner, pixel_params

    checks, case_name = [], '空影格'
    try:
        with CustomRunner() as runner:
            params = pixel_params(_defaults(definition), definition.get('params_schema', {}),
                                  {'width': 100, 'height': 100})
            base = frame_payload()
            supplied_generic = purpose == 'generic' and isinstance(sample, dict) and bool(sample)
            if supplied_generic:
                # Upstream objects may be repeated by reference in named outputs.
                # Keep the full frame internally consistent instead of retaining
                # stale upstream IDs while replacing only payload.objects.
                base.update(copy.deepcopy(sample))
                base['frame'] = {**frame_payload()['frame'], **sample.get('frame', {})}
                case_name = '提供的上游資料關聯'
                params = pixel_params(_defaults(definition), definition.get('params_schema', {}), base['frame'])
            result = runner.run(definition, base, copy.deepcopy(definition['initial_state']), params)
            _object_outputs(base, result)
            checks.append('上游樣本回傳合法且身份一致的資料' if supplied_generic else '空影格回傳合法資料')
            if purpose == 'generic':
                case_name = '通用物件 ABI'
                if not supplied_generic:
                    base['objects'] = [observed(25), {**observed(70), 'object_id': 'object-8', 'track_id': 'opaque-8'}]
                result = runner.run(definition, base, copy.deepcopy(definition['initial_state']), params)
                _object_outputs(base, result)
                previous_id = base['frame'].get('frame_id', 1)
                previous_time = base['frame'].get('timestamp', .1)
                base['frame']['frame_id'] = previous_id + 1 if isinstance(previous_id, int) else 2
                base['frame']['timestamp'] = previous_time + .1 if isinstance(previous_time, (int, float)) else .2
                result = runner.run(definition, base, result['state'], params)
                _object_outputs(base, result)
                checks.append('物件身份、原始預測與連續 state 合約')
            elif purpose == 'classification':
                params, specs, distinct_thresholds = _classification_specs(params, definition.get('params_schema', {}))
                objects = []
                expected = []
                for index, (label, confidence, decision, route) in enumerate(specs):
                    item = observed(20 + index * 5)
                    item.update(object_id=f'item-{index}', track_id=f'track-{index}', classification={
                        'label': label, 'confidence': confidence,
                        'classes': [{'name': label, 'confidence': confidence}]})
                    objects.append(item)
                    expected.append((item['object_id'], decision, route))
                for suffix, prediction in [('missing', 'missing'), ('null', None), ('empty', {})]:
                    item = {**observed(50), 'object_id': f'item-{suffix}', 'track_id': f'track-{suffix}'}
                    if prediction != 'missing':
                        item['classification'] = prediction
                    objects.append(item)
                    expected.append((item['object_id'], 'UNKNOWN', 'REVIEW'))
                case_name = '分類門檻、等號與缺少預測'
                payload = frame_payload(objects=objects)
                output = runner.run(definition, payload, copy.deepcopy(definition['initial_state']), params)
                _object_outputs(payload, output)
                by_id = {item['object_id']: item for item in output['outputs'].get('objects', [])}
                if len(by_id) != len(objects):
                    raise ValueError('分類判斷必須保留每件產品，低信心與缺少預測應標 UNKNOWN')
                for identity, label, route in expected:
                    if (by_id.get(identity, {}).get('decision_label'),
                            by_id.get(identity, {}).get('route')) != (label, route):
                        raise ValueError(f'獨立分類案例 {identity} 應為 {label}/{route}')
                checks.append('逐件分類、門檻等號、未知與缺少/無效分數')
                checks.append('類別獨立門檻與預設門檻差異' if distinct_thresholds else
                              'schema 固定各類門檻，未驗收動態門檻差異')
            elif purpose == 'count':
                event = {'type': 'crossed', 'track_id': 'opaque-7', 'line_id': 'line-a',
                         'run_epoch': 'epoch-one', 'frame_id': 1, 'direction': 'positive', 'label': 'A'}
                state = copy.deepcopy(definition['initial_state'])
                cases = [([event], 1), ([event], 1), ([], 1),
                         ([{**event, 'line_id': 'line-b'}], 2),
                         ([{**event, 'type': 'ignored', 'track_id': 'other'}], 2),
                         ([{**event, 'track_id': 'opaque-8', 'label': 'UNKNOWN'}], 3),
                         ([{**event, 'run_epoch': 'epoch-two'}], 4)]
                for index, (events, expected_total) in enumerate(cases, 1):
                    case_name = f'去重計數第 {index} 筆'
                    output = runner.run(definition, frame_payload(index, events=events), state, params)
                    if output['metrics'].get('total') != expected_total:
                        raise ValueError(f'獨立計數案例第 {index} 筆 total 應為 {expected_total}')
                    state = output['state']
                if output['metrics'].get('by_class') != {'A': 3, 'UNKNOWN': 1}:
                    raise ValueError('不同線/epoch 各自計數；分類快照應為 A=3、UNKNOWN=1')
                checks.append('事件重送、空影格、不透明身份、不同線/epoch 與 UNKNOWN 累積')
                case_name = '計數容量上限'
                state = copy.deepcopy(definition['initial_state'])
                limited, capacity = _capacity_setting(params, definition.get('params_schema', {}), 'max_keys')
                output = runner.run(definition, frame_payload(1, events=[
                    {**event, 'track_id': f'capacity-{index}'} for index in range(capacity)]), state, limited)
                state = output['state']
                try:
                    runner.run(definition, frame_payload(2, events=[{**event, 'track_id': 'capacity-overflow'}]), state, limited)
                except ValueError as exc:
                    if not any(word in str(exc).lower() for word in ('capacity', 'max_keys', '容量', '上限', 'limit')):
                        raise
                else:
                    raise ValueError('達 max_keys 必須明確失敗，不可丟棄已計數身份或繼續無界累積')
                checks.append('max_keys 滿額時明確失敗')
            elif purpose == 'crossing':
                params.update(line={'x1': 50, 'y1': 20, 'x2': 50, 'y2': 80},
                              line_id='line-a', direction='positive', margin=2,
                              confirm_frames=1, max_gap_seconds=1)
                cases = [
                    ('正向穿越', [observed(70), observed(30)], {}, 1),
                    ('反向不算', [observed(30), observed(70)], {}, 0),
                    ('線段延伸線不算', [observed(70, 95), observed(30, 95)], {}, 0),
                    ('首次出現在下游不算', [observed(30), observed(25)], {}, 0),
                    ('容許帶抖動不算', [observed(70), observed(49), observed(70)], {}, 0),
                    ('跨容許帶後確認', [observed(70), observed(49), observed(30)], {}, 1),
                    ('只預測的座標不算', [observed(70), observed(30, reliable=False)], {}, 0),
                    ('預測後重新觀測不補算', [observed(70), observed(30, reliable=False), observed(25)], {}, 0),
                    ('兩次新側才確認', [observed(70), observed(49), observed(30), observed(25)], {'confirm_frames': 2}, 1),
                    ('確認前返回原側取消', [observed(70), observed(30), observed(70)], {'confirm_frames': 2}, 0),
                    ('負向穿越', [observed(30), observed(70)], {'direction': 'negative'}, 1),
                    ('雙向穿越', [observed(70), observed(30), observed(70)], {'direction': 'both'}, 2),
                    ('任意水平線', [observed(50, 30), observed(50, 70)],
                     {'line': {'x1': 20, 'y1': 50, 'x2': 80, 'y2': 50}}, 1),
                ]
                for label, objects, overrides, wanted in cases:
                    case_name = label
                    state, emitted = copy.deepcopy(definition['initial_state']), []
                    settings = {**params, **overrides}
                    for index, obj in enumerate(objects, 1):
                        obj = {**obj, 'track_id': 'opaque-track', 'decision_label': 'classified-A'}
                        payload = frame_payload(index, objects=[obj])
                        output = runner.run(definition, payload, state, settings)
                        emitted.extend(event for event in output['events'] if event.get('type') == 'crossed')
                        for event in output['events']:
                            if event.get('type') != 'crossed':
                                continue
                            required = {'track_id': 'opaque-track', 'line_id': 'line-a',
                                        'run_epoch': 'epoch-one', 'frame_id': index, 'label': 'classified-A'}
                            if any(event.get(key) != value for key, value in required.items()):
                                raise ValueError(f'跨線事件缺少或改寫身份／影格／分類欄位: 預期 {required}')
                            if event.get('direction') not in ('positive', 'negative'):
                                raise ValueError('crossed.direction 應為實際 positive/negative')
                        state = output['state']
                    if len(emitted) != wanted:
                        raise ValueError(f'獨立跨線案例「{label}」應有 {wanted} 個 crossed，實際 {len(emitted)}')
                    directions = ['positive', 'negative'] if label == '雙向穿越' else [
                        'negative' if settings['direction'] == 'negative' else 'positive'] * wanted
                    if [event['direction'] for event in emitted] != directions:
                        raise ValueError(f'crossed.direction 應為 {directions}')
                    checks.append(label)
                case_name = '觀測過期與缺少 track_id'
                first = runner.run(definition, frame_payload(1, [observed(70)]), copy.deepcopy(definition['initial_state']), params)
                expired = runner.run(definition, frame_payload(30, [observed(30)]), first['state'], params)
                missing = {key: value for key, value in observed(30).items() if key != 'track_id'}
                untracked = runner.run(definition, frame_payload(31, [missing]), expired['state'], params)
                if expired['events'] or untracked['events']:
                    raise ValueError('過期觀測與缺少 track_id 時不得發 crossed')
                checks.append(case_name)
                case_name = '追蹤容量上限'
                limited, capacity = _capacity_setting(params, definition.get('params_schema', {}), 'max_tracks')
                objects = [{**observed(70), 'object_id': f'capacity-{index}', 'track_id': f'capacity-{index}'} for index in range(capacity + 1)]
                first = runner.run(definition, frame_payload(1, objects[:capacity]), copy.deepcopy(definition['initial_state']), limited)
                try:
                    runner.run(definition, frame_payload(2, objects[capacity:]), first['state'], limited)
                except ValueError as exc:
                    if not any(word in str(exc).lower() for word in ('capacity', 'max_tracks', '容量', '上限', 'limit')):
                        raise
                else:
                    raise ValueError('達 max_tracks 必須明確失敗，不能无界保存正在使用的身份')
                checks.append('max_tracks 滿額時明確失敗')
        return {'passed': True, 'checks': checks, 'error': None}
    except ProbeConfiguration as exc:
        return {'passed': False, 'checks': checks, 'case': case_name,
                'status': 'needs_configuration', 'error': str(exc)}
    except (ValueError, RuntimeError, KeyError, TypeError, OSError, RecursionError) as exc:
        return {'passed': False, 'checks': checks, 'case': case_name,
                'error': f'{case_name}: {str(exc)[:1800]}'}
