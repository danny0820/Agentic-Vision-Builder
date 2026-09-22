"""Actual-model Application + Real-time validation on attributed public photos.

The graphs below are test cases, never user-facing templates. --phase agent
also calls the configured provider (paid quota) to generate a custom node and
compose a graph from natural language. All records use a copied test runtime.
"""
import argparse
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.validation_helpers import good, save

HARNESS_VERSION = 2


def graph(report, *, classify=False, count=True, roi=None, line=None, custom=None):
    nodes = []

    def add(identifier, kind, **data):
        nodes.append({'id': identifier, 'position': {'x': len(nodes) % 3 * 280,
                      'y': len(nodes) // 3 * 180}, 'data': {'kind': kind, **data}})

    add('input', 'input')
    if roi is not None:
        add('roi', 'detection_roi', params={'roi': roi})
    add('detect', 'detector', artifact_id=report['detector_artifact'], params={'confidence': .4})
    add('track', 'tracker')
    if classify:
        add('crop', 'object_crop', params={'padding': 0})
        add('classify', 'classifier', artifact_id=report['classifier_artifact'])
        add('decision', 'custom_logic', definition_id='application-classification-decision',
            definition_version=1, params={'routes': {label: label for label in ('apple', 'banana', 'orange')},
                                         'default_threshold': .8, 'thresholds': {}})
    if count:
        add('count', 'custom_logic', definition_id=custom or 'application-line-contact-count',
            definition_version=1, params={'line': line or {'x1': .5, 'y1': 0., 'x2': .5, 'y2': 1.}})
    add('result', 'result')
    return {'name': 'Validation fixture', 'nodes': nodes, 'edges': [
        {'id': f'edge-{i}', 'source': a['id'], 'target': b['id']}
        for i, (a, b) in enumerate(zip(nodes, nodes[1:]))]}


def prepare_videos(fixtures, directory, manifest):
    directory.mkdir(parents=True, exist_ok=True)
    source = fixtures / manifest['composition']['video_path']
    assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest['composition']['video_sha256']
    capture = cv2.VideoCapture(str(source))
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    assert len(frames) == manifest['composition']['frame_count']
    truth = manifest['composition']['objects']
    assert len(truth) == len(frames)
    cases = {'return-and-dwell': (frames + [frames[-1]] * 8 + list(reversed(frames)),
                                  truth + [truth[-1]] * 8 + list(reversed(truth))),
             'empty': ([np.full_like(frames[0], 255)] * 6, [[] for _ in range(6)])}
    videos = {'forward': (source, len(frames), truth)}
    derived = []
    for name, (images, expected_objects) in cases.items():
        path = directory / f'{name}.avi'
        h, w = images[0].shape[:2]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 12., (w, h))
        if not writer.isOpened():
            raise RuntimeError('MJPG writer unavailable')
        try:
            for image in images:
                writer.write(image)
        finally:
            writer.release()
        videos[name] = (path, len(images), expected_objects)
        derived.append({'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'frames': len(images), 'license': 'CC-BY-SA-4.0',
                        'modification': 'Reencoded forward, dwell and reverse public-photo frames' if name != 'empty' else 'Synthetic empty control'})
    save(directory / 'manifest.json', {'source_manifest': str(fixtures / 'manifest.json'),
        'scope': 'Composed real public photos; no physical production or camera accuracy claim', 'derived': derived})
    return videos


def observe_executor():
    """Only records returned real results; never substitutes pixels or predictions."""
    from backend.pipeline_runtime import PipelineExecutor
    original = PipelineExecutor.process
    observations = {}

    def process(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        observations.setdefault(result['frame']['session_id'], []).append(copy.deepcopy(result))
        return result

    PipelineExecutor.process = process
    return observations


def run_video(client, pid, flow, video, directory, observations):
    directory.mkdir(parents=True, exist_ok=True)
    path, expected_frames, truth = video
    uploaded = good(client.post(f'/api/projects/{pid}/realtime/videos', files={
        'file': (path.name, path.read_bytes(), 'video/x-msvideo')}))
    session = good(client.post(f'/api/projects/{pid}/realtime', json={
        'pipeline_id': flow['id'], 'source': {'kind': 'video', 'video_id': uploaded['id']}}))
    deadline = time.monotonic() + 600
    while session['status'] in ('starting', 'running', 'stopping'):
        if time.monotonic() > deadline:
            good(client.post(f'/api/realtime/sessions/{session["id"]}/stop'))
            raise RuntimeError('Real-time validation exceeded 600 seconds')
        time.sleep(.2)
        session = good(client.get(f'/api/realtime/sessions/{session["id"]}'))
    save(directory / 'session.json', session)
    frames = observations.get(session['id'], [])
    save(directory / 'frames.json', frames)
    save(directory / 'expected-objects.json', truth)
    save(directory / 'pipeline.json', flow)
    if session['status'] != 'completed' or session['processed_frames'] != expected_frames:
        raise RuntimeError(f'Real-time did not complete all {expected_frames} frames: {session.get("error") or session["status"]}')
    if len(frames) != expected_frames:
        raise RuntimeError('Evidence recorder missed processed frames')
    assert session.get('preview_url'), 'Completed session must expose its preview image'
    response = client.get(session['preview_url'])
    assert response.status_code == 200, 'Preview image could not be read'
    assert response.headers.get('content-type', '').startswith('image/jpeg'), 'Preview must be JPEG'
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None, 'Preview JPEG is invalid'
    expected_shape = (frames[-1]['frame']['height'], frames[-1]['frame']['width'])
    assert image.shape[:2] == expected_shape, 'Preview must retain original frame dimensions'
    (directory / 'preview.jpg').write_bytes(response.content)
    session['validation_preview'] = {'readable': True, 'width': image.shape[1], 'height': image.shape[0]}
    save(directory / 'session.json', session)
    return session, frames


def count_configuration(flow, count_id, frame):
    from backend.custom_runner import pixel_params
    data = next(node['data'] for node in flow['nodes'] if node['id'] == count_id)
    schema = data['definition_snapshot']['params_schema']
    values = pixel_params(data.get('params', {}), schema, frame)
    lines = [key for key, child in schema.get('properties', {}).items()
             if child.get('format') == 'line' or child.get('type') == 'line']
    assert len(lines) == 1, 'Counting fixture must have one editable line parameter'
    line = values[lines[0]]
    assert abs(line['x1'] - line['x2']) < 1.e-8, 'Independent fixture oracle requires a vertical line'
    assert isinstance(values.get('line_id'), str) and values['line_id'], 'Count line needs an identity'
    return line, values['line_id']


def check_counts(frames, count_id, expected, expected_classes=None, *, flow):
    """Independent vertical rectangle/segment oracle; no custom-node code is reused."""
    assert frames, 'No frames to evaluate'
    line, line_id = count_configuration(flow, count_id, frames[0]['frame'])
    line_low, line_high = sorted((line['y1'], line['y2']))
    seen, classes, events_total = set(), Counter(), 0
    for index, frame in enumerate(frames):
        new = {}
        for obj in frame['objects']:
            track = obj.get('track_id')
            if obj.get('observed') is not True or isinstance(track, bool) or not isinstance(track, (str, int)) or track == '':
                continue
            key = (frame['frame']['run_epoch'], json.dumps(track), line_id)
            left, top, right, bottom = obj['bbox']
            contact = left <= line['x1'] <= right and max(top, line_low) <= min(bottom, line_high)
            if key not in seen and contact:
                seen.add(key)
                label = obj.get('decision_label') or obj.get('label') or 'UNKNOWN'
                classes[label] += 1
                new[key] = label
        observed = frame['metrics'][count_id]
        assert observed['total'] == len(seen), f'Frame {index}: count disagrees with actual bbox contact'
        assert observed['by_class'] == dict(classes), f'Frame {index}: per-class count disagrees with contact oracle'
        events = [event for event in frame['events'] if event.get('node_id') == count_id]
        assert len(events) == len(new), f'Frame {index}: missing or extra contact events'
        keys = set()
        for event in events:
            assert event.get('type') == 'line_contact', 'Counting events must identify line_contact'
            key = (event.get('run_epoch'), json.dumps(event.get('track_id')), event.get('line_id'))
            assert key in new and key not in keys, f'Frame {index}: event does not match a new real contact'
            assert event.get('label') == new[key], 'Contact event has the wrong product label'
            assert event.get('frame_id') == frame['frame']['frame_id'], 'Contact event has the wrong frame'
            keys.add(key)
        events_total += len(events)
    # All fixture clips begin before the products reach the centre line.
    assert frames[0]['metrics'][count_id]['total'] == 0, 'New session did not start at zero'
    metrics = frames[-1]['metrics'][count_id]
    assert metrics['total'] == expected, f'Expected {expected} products, observed {metrics}'
    assert events_total == expected, 'Each counted product needs one real contact event'
    if expected_classes is not None:
        assert metrics['by_class'] == expected_classes, f'Unexpected per-class counts: {metrics}'
    return metrics


def check_classification(frames, truth):
    """Join observations to independently recorded source placement in every frame."""
    assert len(frames) == len(truth), 'Missing frame truth'
    correct = evaluated = low_confidence = missed = extra = expected_count = 0
    classes = Counter()
    examples = []
    for frame, expected_objects in zip(frames, truth):
        matched = set()
        expected_count += len(expected_objects)
        for obj in frame['objects']:
            center_x = (obj['bbox'][0] + obj['bbox'][2]) / 2
            center_y = (obj['bbox'][1] + obj['bbox'][3]) / 2
            candidates = [index for index, expected in enumerate(expected_objects)
                          if expected['bbox'][0] <= center_x <= expected['bbox'][2]
                          and expected['bbox'][1] <= center_y <= expected['bbox'][3]]
            if len(candidates) != 1 or candidates[0] in matched:
                extra += 1
                examples.append({'frame': frame['frame']['frame_id'], 'error': 'unmatched_or_duplicate_detection', 'object': obj})
                continue
            index = candidates[0]
            matched.add(index)
            expected = expected_objects[index]['class_name']
            actual = obj.get('classification', {}).get('label')
            evaluated += 1
            correct += actual == expected
            classes[expected] += 1
            low_confidence += obj.get('decision_label') == 'UNKNOWN'
            if actual != expected:
                examples.append({'frame': frame['frame']['frame_id'], 'expected': expected, 'object': obj})
        missed += len(expected_objects) - len(matched)
    return {'evaluated_observations': evaluated, 'correct': correct,
            'expected_observations': expected_count, 'missed_observations': missed,
            'extra_observations': extra, 'observed_by_class': dict(classes),
            'accuracy_on_observed_objects': correct / evaluated if evaluated else None,
            'accuracy_including_missed_objects': correct / expected_count if expected_count else None,
            'passed': expected_count > 0 and missed == extra == 0 and correct == expected_count,
            'review_observations': low_confidence,
            'errors': examples[:10], 'scope': 'Correlated video observations, not independent product accuracy'}


def applications(client, args, report, videos, observations):
    pid = report['project_id']
    cases = [
        ('contact-count', {}, 'forward', 3, None),
        ('roi-excludes-orange', {'roi': {'x': .025, 'y': .025, 'w': .6, 'h': .6}}, 'forward', 2, None),
        ('finite-line-apple-only', {'line': {'x1': .5, 'y1': .03, 'x2': .5, 'y2': .3}}, 'forward', 1, None),
        ('same-products-return', {}, 'return-and-dwell', 3, None),
        ('empty-scene', {}, 'empty', 0, None),
        ('classification', {'classify': True, 'count': False}, 'forward', None, None),
        ('classified-contact-count', {'classify': True}, 'forward', 3,
         {'apple': 1, 'banana': 1, 'orange': 1}),
    ]
    for name, options, source, total, classes in cases:
        previous = report.setdefault('applications', {}).get(name, {})
        if previous.get('passed') and previous.get('validation_version') == HARNESS_VERSION:
            continue
        started = time.monotonic()
        result = {'passed': False, 'validation_version': HARNESS_VERSION}
        report['applications'][name] = result
        print('Application:', name, flush=True)
        try:
            body = graph(report, **options)
            body['name'] = name
            flow = good(client.post(f'/api/projects/{pid}/pipelines', json=body))
            loaded = good(client.get(f'/api/projects/{pid}/pipelines/{flow["id"]}'))
            assert flow == loaded, 'Saved graph must reload identically'
            session, frames = run_video(client, pid, flow, videos[source], args.run_dir / name, observations)
            result.update(pipeline_id=flow['id'], session_id=session['id'], frames=len(frames))
            if total is not None:
                result['counts'] = check_counts(frames, 'count', total, classes, flow=flow)
            if options.get('roi'):
                assert all(16 <= obj['bbox'][0] < obj['bbox'][2] <= 400
                           and 16 <= obj['bbox'][1] < obj['bbox'][3] <= 400
                           for frame in frames for obj in frame['objects']), 'Detection escaped ROI'
                assert all(frame['outputs']['roi']['bbox'] == [16, 16, 400, 400] for frame in frames)
                result['roi_evidence'] = {'original_bounds': [16, 16, 400, 400],
                    'all_boxes_within_roi': True,
                    'actual_detector_input_crop_tests': 'tests/test_pipeline_roi.py'}
            if source == 'empty':
                assert all(not frame['objects'] for frame in frames), 'Empty scene produced false detections'
            if options.get('classify'):
                result['classification'] = check_classification(frames, videos[source][2])
                assert result['classification']['passed'], 'Missing, extra or misclassified products in controlled sequence'
            if name == 'contact-count':
                restarted, repeated = run_video(client, pid, flow, videos[source],
                    args.run_dir / 'contact-count-restarted', observations)
                result['restart'] = {'session_id': restarted['id'], 'run_epoch': restarted['run_epoch'],
                    'counts': check_counts(repeated, 'count', total, classes, flow=flow)}
                assert restarted['pipeline_id'] == session['pipeline_id'] == flow['id']
                assert restarted['id'] != session['id'] and restarted['run_epoch'] != session['run_epoch']
                result['restart']['passed'] = True
            result['passed'] = True
        except Exception as error:
            result['error'] = str(error)[:2000]
            print('FAILED:', name, result['error'], flush=True)
        finally:
            result['elapsed_seconds'] = round(time.monotonic() - started, 2)
            save(args.run_dir / 'report.json', report)


def validate_agent_flow(flow, report, count_id):
    from backend.custom_runner import params_with_defaults
    from backend.pipeline_runtime import detection_roi, validate_graph
    ordered = validate_graph(flow)
    indexed = {node['data']['kind']: (index, node) for index, node in enumerate(ordered)
               if node['data']['kind'] != 'custom_logic'}
    for kind in ('detection_roi', 'detector', 'tracker', 'object_crop', 'classifier'):
        assert kind in indexed, f'Agent omitted requested {kind}'
    detector = indexed['detector'][1]['data']
    classifier = indexed['classifier'][1]['data']
    assert detector['artifact_id'] == report['detector_artifact'], 'Agent selected wrong requested detector'
    assert classifier['artifact_id'] == report['classifier_artifact'], 'Agent selected wrong requested classifier'
    assert detector.get('params', {}).get('confidence', .25) == .4, 'Agent ignored 40% detection confidence'
    roi = detection_roi(indexed['detection_roi'][1]['data'].get('params', {}))
    assert roi == {'x': 0., 'y': 0., 'w': 1., 'h': 1.}, 'Agent ignored full-frame ROI'
    decisions = [(index, node) for index, node in enumerate(ordered)
                 if node['data'].get('definition_id') == 'application-classification-decision']
    assert len(decisions) == 1, 'Agent omitted the existing product classification decision node'
    decision_index, decision = decisions[0]
    data = decision['data']
    params = params_with_defaults(data.get('params', {}), data['definition_snapshot']['params_schema'])
    assert params['default_threshold'] == .8 and all(value == .8 for value in params['thresholds'].values()), 'Agent ignored 80% classification confidence'
    assert set(params['routes']) == {'apple', 'banana', 'orange'}, 'Agent omitted actual model classes'
    count_index = next(index for index, node in enumerate(ordered) if node['id'] == count_id)
    sequence = [indexed[kind][0] for kind in ('detection_roi', 'detector', 'tracker', 'object_crop', 'classifier')]
    sequence += [decision_index, count_index]
    assert sequence == sorted(sequence), 'Agent did not classify and decide before counting'
    line, _ = count_configuration(flow, count_id, {'width': 640, 'height': 640})
    assert line['x1'] == line['x2'] == 320 and sorted((line['y1'], line['y2'])) == [0, 640], 'Agent ignored requested centre line geometry'


def live_agent(client, args, report, videos, observations):
    pid = report['project_id']
    result = report.setdefault('agent', {})
    if result.get('passed') and result.get('validation_version') == HARNESS_VERSION:
        return
    result.update(passed=False, validation_version=HARNESS_VERSION)
    if not result.get('definition_id'):
        upstream = graph(report, classify=True, count=False)
        prompt = ('請建立一個可編輯的「展示碰線計數」功能節點。上游已偵測、追蹤並逐件分類。'
                  '我要自己在影像上畫一條有限長度的計數線，只要物件偵測框碰到線就加一，'
                  '第一次出現已碰線也算，同一產品停在線上、離開後再碰線都只算一次。'
                  '線段延長線不算，只有預測沒有實際偵測也不算。'
                  '顯示累積總數與各產品類別數量，優先使用產品分類判斷結果，低信心的待確認產品也保留。'
                  '請提供可在畫面調整的計數線、線段名稱和最多記錄數量；滿額明確停止。'
                  '每次加一也要留下一筆碰線事件，包含產品身分、線段名稱和產品類別，事件種類使用既有的 line_contact。'
                  '請自行加入連續影格測試，我不會写程式或 JSON。')
        reply = good(client.post(f'/api/projects/{pid}/custom-node-agent', json={
            'prompt': prompt, 'current_flow': upstream}))
        save(args.run_dir / 'agent-generated-node.json', reply)
        result.update(provider=reply['provider'], model=reply['model'],
                      generation_passed=reply['passed'], repair_attempts=reply['repair_attempts'])
        if not reply['passed'] or len(reply['definitions']) != 1:
            raise RuntimeError(f'Agent node generation failed: {reply.get("error")}')
        definition = good(client.post('/api/custom-nodes', json=reply['definitions'][0]))
        if definition.get('requirements', {}).get('requires') != ['tracking']:
            # Extra semantic prerequisites are acceptable if fulfilled by the graph;
            # tracking must always be present for identity-based contact counting.
            assert 'tracking' in definition.get('requirements', {}).get('requires', []), 'Agent omitted tracking requirement'
        result.update(definition_id=definition['id'], definition_name=definition['name'],
                      definition_version=definition['version'], code_hash=definition['code_hash'])
        (args.run_dir / 'agent-generated-node.py').write_text(definition['code'], encoding='utf-8')
        save(args.run_dir / 'report.json', report)
    if not result.get('pipeline_id'):
        detector_description = ('已訓練的水果物件偵測模型' if report.get('detector_origin') == 'trained_product_detector'
                                else '匯入的通用水果偵測模型')
        prompt = (f'請直接建立可載入 Application 的應用流程，使用目前專案的水果分類模型以及{detector_description}。'
                  '先框選整張畫面作為檢測 ROI，偵測並追蹤產品，再逐件裁切分類，'
                  '分類門檻80%，依模型實際的 apple、banana、orange 類別分流。'
                  f'請使用剛建立的「{result["definition_name"]}」作碰線計數，不要使用中心跨線判斷。'
                  '計數線放在畫面左右正中央，從最上方到最下方；偵測信心門檻40%。'
                  '同一產品碰線只算一次，結果顯示總數與各類產品數量，最後連接結果輸出。'
                  '這次只建立應用流程，不需要重新訓練，也不要啟動相機。')
        reply = good(client.post('/api/agent/chat', data={'project_id': pid, 'prompt': prompt}))
        save(args.run_dir / 'agent-application-reply.json', reply)
        plan = reply.get('application_plan')
        if not plan or not plan['ready']:
            raise RuntimeError('Agent did not produce a ready application graph')
        from backend.pipeline_runtime import validate_graph
        ordered = validate_graph(plan)
        kinds = [node['data']['kind'] for node in ordered]
        assert all(kind in kinds for kind in ('detection_roi', 'detector', 'tracker', 'object_crop', 'classifier'))
        count_node = next(node for node in ordered if node['data'].get('definition_id') == result['definition_id'])
        flow = good(client.post(f'/api/projects/{pid}/pipelines', json={key: plan[key] for key in ('name', 'nodes', 'edges')}))
        result.update(pipeline_id=flow['id'], count_node_id=count_node['id'], node_kinds=kinds)
        save(args.run_dir / 'report.json', report)
    flow = good(client.get(f'/api/projects/{pid}/pipelines/{result["pipeline_id"]}'))
    validate_agent_flow(flow, report, result['count_node_id'])
    result['requested_flow_settings_verified'] = True
    first_session = None
    for name, source, total in [('forward', 'forward', 3), ('empty', 'empty', 0),
                                ('return-and-dwell', 'return-and-dwell', 3),
                                ('restarted-forward', 'forward', 3)]:
        case = {'passed': False}
        result.setdefault('runs', {})[name] = case
        try:
            session, frames = run_video(client, pid, flow, videos[source],
                args.run_dir / f'agent-application-{name}', observations)
            case.update(session_id=session['id'], run_epoch=session['run_epoch'], frames=len(frames))
            case['counts'] = check_counts(frames, result['count_node_id'], total,
                {'apple': 1, 'banana': 1, 'orange': 1} if total else {}, flow=flow)
            if total:
                case['classification'] = check_classification(frames, videos[source][2])
                assert case['classification']['passed'], 'Agent flow missed or misclassified products'
            else:
                assert all(not frame['objects'] for frame in frames), 'Empty Agent scene produced false detections'
            if first_session is None:
                first_session = session
                result.update(session_id=session['id'], frames=len(frames),
                              counts=case['counts'], classification=case['classification'])
            else:
                assert session['pipeline_id'] == first_session['pipeline_id'] == flow['id']
                assert session['id'] != first_session['id'] and session['run_epoch'] != first_session['run_epoch']
            case['passed'] = True
        except Exception as error:
            case['error'] = str(error)[:2000]
            raise
        finally:
            save(args.run_dir / 'report.json', report)
    result['passed'] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-run-dir', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, default=REPO / 'data/system-validation-20260922/applications')
    parser.add_argument('--fixtures', type=Path, default=REPO / 'data/application-smoke-fixtures')
    parser.add_argument('--phase', choices=['applications', 'agent', 'all'], default='applications')
    parser.add_argument('--cuda-visible-devices', default='', help='Optional reserved GPU UUID; overrides .env only for this validation process')
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    if not args.run_dir.is_relative_to(REPO / 'data/system-validation-20260922'):
        parser.error('Use an isolated run below data/system-validation-20260922')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    source = json.loads((args.model_run_dir / 'report.json').read_text())
    report_path = args.run_dir / 'report.json'
    if report_path.exists():
        report = json.loads(report_path.read_text())
    else:
        shutil.copytree(args.model_run_dir / 'runtime', args.run_dir / 'runtime')
        report = {'started_at': time.time(), 'project_id': source['project_id'],
                  'classifier_artifact': source['classifier_artifact'],
                  'detector_artifact': source.get('product_detector_artifact') or source.get('imported_detector_artifact') or source['detector_artifact'],
                  'model_run_dir': str(args.model_run_dir.resolve()),
                  'scope': 'Actual API + real models + isolated custom runner; composed public-photo videos, not production accuracy'}
        save(report_path, report)
    report['validation_version'] = HARNESS_VERSION
    report['detector_origin'] = ('trained_product_detector'
        if report['detector_artifact'] == source.get('product_detector_artifact')
        else 'imported_pretrained_model'
        if report['detector_artifact'] == source.get('imported_detector_artifact')
        else 'trained_in_model_validation')
    report['detector_training_claim'] = ('Application results use the imported detector; '
        'they do not establish the accuracy of the separately trained detector.'
        if report['detector_origin'] == 'imported_pretrained_model'
        else 'Application results use the detector trained in the source validation run.')
    save(report_path, report)
    from scripts.launch import load_environment
    os.environ.update(load_environment(REPO))
    if args.cuda_visible_devices:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda_visible_devices
    os.environ.update(INSPECTFLOW_DATA=str(args.run_dir / 'runtime'), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    from fastapi.testclient import TestClient
    from backend import main as api
    if args.phase in ('agent', 'all'):
        from backend import agent_provider
        original_client = agent_provider._client
        provider_events = []

        def provider_client():
            client = original_client()

            def observe_response(response):
                # Status only: never persist credentials, headers, URLs or
                # provider error bodies that may echo request information.
                provider_events.append({'at': time.time(), 'status': response.status_code})
                save(args.run_dir / 'provider-events.json', provider_events)

            client.event_hooks['response'].append(observe_response)
            return client

        agent_provider._client = provider_client
    import torch
    torch.set_num_threads(4)
    manifest = json.loads((args.fixtures / 'manifest.json').read_text())
    videos = prepare_videos(args.fixtures, args.run_dir / 'videos', manifest)
    observations = observe_executor()
    with TestClient(api.app) as client:
        try:
            if args.phase in ('applications', 'all'):
                applications(client, args, report, videos, observations)
            if args.phase in ('agent', 'all'):
                live_agent(client, args, report, videos, observations)
            report.pop('error', None)
        except Exception as error:
            report['error'] = str(error)[:2000]
            report.setdefault('failure_history', []).append({'at': time.time(), 'error': report['error']})
            raise
        finally:
            report['finished_at'] = time.time()
            report['applications_passed'] = bool(report.get('applications')) and all(case.get('passed') for case in report['applications'].values())
            save(report_path, report)
    print(json.dumps({key: value for key, value in report.items() if key != 'applications'}, ensure_ascii=False, indent=2))
    if args.phase != 'agent' and not report['applications_passed']:
        raise SystemExit('At least one application case failed; inspect report.json')


if __name__ == '__main__':
    main()
