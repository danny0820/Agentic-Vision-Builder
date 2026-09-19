"""Opt-in real Train / Inference / Agent / Application API smoke.

Uses public fixture photos, local trusted weights and the configured Gemini key.
All records live in a separate ignored run directory. No running service is used.
This is an integration check on a tiny dataset, not an accuracy benchmark.
"""

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def good(response):
    if response.status_code != 200:
        raise RuntimeError(f'{response.request.url.path}: {response.status_code} {response.text[:2000]}')
    return response.json()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def switch(client, pid, method, mode, **changes):
    current = good(client.get(f'/api/projects/{pid}'))
    current.update(copy.deepcopy(current['workspaces'].get(f'{method}:{mode}', {})))
    if 'training' in changes:
        changes['training'] = {**current.get('training', {}), **changes['training']}
    current.update(method=method, mode=mode, **changes)
    return good(client.put(f'/api/projects/{pid}', json=current))


def wait_job(client, job, timeout=1200):
    deadline, previous = time.monotonic() + timeout, None
    while job['status'] in ('queued', 'running'):
        status = (job['status'], job.get('stage'), job.get('progress'))
        if status != previous:
            print('job:', status, flush=True)
            previous = status
        if time.monotonic() > deadline:
            good(client.post(f'/api/jobs/{job["id"]}/cancel'))
            raise RuntimeError('Training/inference exceeded smoke timeout; cancellation requested')
        time.sleep(.5)
        job = good(client.get(f'/api/jobs/{job["id"]}'))
    if job['status'] != 'completed' or any(row.get('error') for row in job.get('results', [])):
        raise RuntimeError(f'Job failed: {job.get("error") or job.get("results")}')
    return job


def models(client, args, report, manifest):
    pid = report['project_id']
    if 'classifier_artifact' not in report:
        # Exercise the same multipart importer used by the Train page.
        rows, uploads = [], []
        for item in manifest['images']:
            if item['split'] not in ('train', 'validation') or item.get('classifier_unavailable'):
                continue
            relative = 'images/' + item['sha256'] + '.jpg'
            rows.append({'image_path': relative, 'split': item['split'],
                         'group_id': item['group_id'],
                         'target': {'classification_label': item['class_name']}})
            uploads.append(('images', ('dataset/' + relative,
                            (args.fixtures / item.get('classifier_path', item['path'])).read_bytes(), 'image/jpeg')))
        uploads.insert(0, ('file', ('dataset.json', json.dumps({'samples': rows}), 'application/json')))
        imported = good(client.post(f'/api/projects/{pid}/training-datasets/classifier', files=uploads))
        config = {'model_path': str(REPO / 'models/efficientnet_v2_s-dd5fe13b.pth'),
                  'dataset_path': imported['dataset_path'], 'size': 96,
                  'epochs': args.epochs, 'batch': 8, 'learning_rate': .0003,
                  'patience': 0, 'seed': 37, 'device': args.device}
        switch(client, pid, 'classifier', 'train', training=config)
        job = wait_job(client, good(client.post(f'/api/projects/{pid}/train',
                                               json={'method': 'classifier'})))
        artifacts = good(client.get(f'/api/projects/{pid}/artifacts'))
        artifact = next(item for item in artifacts if item['id'] == job['artifact_id'])
        report.update(classifier_artifact=artifact['id'], training={
            'job_id': job['id'], 'config': config, 'metadata': artifact['metadata'],
            'imported_images': imported['image_count']})
        save(args.run_dir / 'report.json', report)
    if 'inference' not in report:
        version = good(client.post(f'/api/projects/{pid}/versions', json={
            'artifact_id': report['classifier_artifact'], 'name': 'Tiny fruit smoke',
            'recognition_only': True}))
        ids, labels = [], {}
        uploaded = report.setdefault('inference_images', {})
        for item in manifest['images']:
            if item['split'] != 'test' or item.get('classifier_unavailable'):
                continue
            if item['id'] not in uploaded:
                image = good(client.post(f'/api/projects/{pid}/images', files={
                    'file': (item['sha256'] + '.jpg', (args.fixtures / item.get('classifier_path', item['path'])).read_bytes(), 'image/jpeg')}))
                uploaded[item['id']] = image['id']
                save(args.run_dir / 'report.json', report)
            ids.append(uploaded[item['id']])
            labels[uploaded[item['id']]] = item['class_name']
        switch(client, pid, 'classifier', 'inference')
        job = wait_job(client, good(client.post(f'/api/projects/{pid}/run', json={
            'version_id': version['id'], 'image_ids': ids})))
        report['inference'] = {'version_id': version['id'], 'job_id': job['id'],
                               'expected_labels': labels, 'results': job['results']}
        save(args.run_dir / 'report.json', report)
    if 'detector_artifact' not in report:
        switch(client, pid, 'detector', 'train', training={'size': 640, 'device': 'cpu'})
        artifact = good(client.post(f'/api/projects/{pid}/import-model', json={
            'method': 'detector', 'model_path': str(REPO / 'models/yolo26n.pt')}))
        report['detector_artifact'] = artifact['id']
        report['detector_classes'] = artifact['metadata']['class_names']
        save(args.run_dir / 'report.json', report)


PROMPTS = {
    'crossing': '建立一個可編輯的跨有限線段事件節點。上游是物件偵測、追蹤、逐件分類與分類判斷。'
        '物件原圖像素中心從線段右邊移到左邊時發出 crossed；使用規格的 positive 方向。'
        '所有線、方向與容許帶參數都可修改。支援確認影格、失聯逾時、不可靠觀測、有限容量。'
        '事件 label 優先使用 decision_label，沒有才用 classification.label，最後 label。'
        '不累積總數。只生成一個 purpose=crossing 節點並附連續影格 expected 測試。',
    'count': '建立一個可編輯的產品去重計數節點，讀上游 crossed 事件。'
        '依 run_epoch/track_id/line_id 去重；同物件不同線可以各計一次。'
        'metrics.total 與 metrics.by_class 為累積快照，UNKNOWN 也保留。'
        'state 容量有明確上限並在滿時失敗，不能淘汰舊鍵而重算。'
        '只生成一個 purpose=count 節點，包含重送、空影格、不同線測試。',
    'classification': '建立一個可編輯的逐件產品分類分流判斷節點，上游使用現有分類模型。'
        '以 classification 的 label/confidence 判斷，參數 routes 預設 '
        '{apple:APPLE,banana:BANANA,orange:ORANGE}，default_threshold=0.8，thresholds={}。'
        '類別有對應路由且達到門檻才通過，否則 decision_label=UNKNOWN、route=REVIEW。'
        '保留輸入物件的全部欄位，不製造模型結果。只生成一個 purpose=classification 節點。',
}


def generate_nodes(client, args, report):
    from backend import agent_provider
    # Observe actual network replies without replacing the provider or recording
    # credentials, request headers, prompts, or response text.
    post = agent_provider._post

    def observed_post(*arguments, **keywords):
        reply = post(*arguments, **keywords)
        metadata = {'usage': reply.get('usageMetadata', reply.get('usage', {})),
                    'finish_reasons': [item.get('finishReason', item.get('finish_reason'))
                                       for item in reply.get('candidates', reply.get('choices', []))]}
        index = len(list(args.run_dir.glob('provider-metadata-*.json'))) + 1
        save(args.run_dir / f'provider-metadata-{index:02d}.json', metadata)
        print('provider metadata:', metadata, flush=True)
        return reply

    agent_provider._post = observed_post
    complete = agent_provider.complete

    def observed_complete(*arguments, **keywords):
        reply = complete(*arguments, **keywords)
        index = len(list(args.run_dir.glob('provider-reply-*.json'))) + 1
        # complete() has already removed credentials and hidden thought parts.
        save(args.run_dir / f'provider-reply-{index:02d}.json', reply)
        return reply

    agent_provider.complete = observed_complete
    pid = report['project_id']
    kinds = ['input', 'detector', 'tracker', 'object_crop', 'classifier', 'result']
    nodes = []
    for index, kind in enumerate(kinds):
        data = {'kind': kind}
        if kind in ('detector', 'classifier'):
            data['artifact_id'] = report[f'{kind}_artifact']
        if kind == 'detector':
            data['params'] = {'confidence': .4}
        nodes.append({'id': f'upstream-{kind}', 'position': {'x': index * 220, 'y': 80}, 'data': data})
    graph = {'name': 'Observed upstream for Agent smoke', 'nodes': nodes, 'edges': [
        {'id': f'upstream-edge-{index}', 'source': first['id'], 'target': second['id']}
        for index, (first, second) in enumerate(zip(nodes, nodes[1:]))]}
    sample_path = args.run_dir / 'agent-real-upstream.json'
    if not sample_path.exists():
        flow = good(client.post(f'/api/projects/{pid}/pipelines', json=graph))
        manifest = json.loads((args.fixtures / 'manifest.json').read_text())
        still = args.fixtures / manifest['composition']['image_path']
        if 'preview_image_id' not in report:
            image = good(client.post(f'/api/projects/{pid}/images', files={
                'file': (still.name, still.read_bytes(), 'image/png')}))
            report['preview_image_id'] = image['id']
            save(args.run_dir / 'report.json', report)
        sample = good(client.post(f'/api/projects/{pid}/pipelines/{flow["id"]}/preview',
                                  json={'image_id': report['preview_image_id']}))
        save(sample_path, sample)
    sample = json.loads(sample_path.read_text())
    report.setdefault('agent', {})
    for purpose, prompt in PROMPTS.items():
        if report['agent'].get(purpose, {}).get('definition_id'):
            continue
        print('real Gemini generation:', purpose, flush=True)
        started = time.monotonic()
        request = {
            'prompt': prompt, 'required_checks': [purpose],
            'current_flow': graph, 'upstream_sample': sample}
        previous_path = args.run_dir / f'agent-{purpose}.json'
        if previous_path.exists():
            previous = json.loads(previous_path.read_text())
            drafts = previous.get('definitions') or previous.get('drafts') or []
            if not previous.get('passed') and drafts:
                request['definition'] = drafts[0]
                request['prompt'] += '\n請修正上一份草稿的驗證錯誤：' + str(previous.get('error', ''))[:2000]
        response = good(client.post(f'/api/projects/{pid}/custom-node-agent', json=request))
        save(args.run_dir / f'agent-{purpose}.json', response)
        evidence = {'passed': response['passed'], 'repair_attempts': response['repair_attempts'],
                    'provider': response['provider'], 'model': response['model'],
                    'elapsed_seconds': round(time.monotonic() - started, 2),
                    'error': response.get('error'), 'tests': response['tests']}
        report['agent'][purpose] = evidence
        save(args.run_dir / 'report.json', report)
        if not response['passed'] or len(response['definitions']) != 1:
            raise RuntimeError(f'Actual Agent {purpose} failed: {response.get("error")}')
        definition = good(client.post('/api/custom-nodes', json=response['definitions'][0]))
        evidence.update(definition_id=definition['id'], definition_version=definition['version'],
                        code_hash=definition['code_hash'])
        (args.run_dir / f'agent-{purpose}.py').write_text(definition['code'], encoding='utf-8')
        save(args.run_dir / 'report.json', report)


def application(client, args, report, manifest):
    pid = report['project_id']
    nodes = []

    def add(identifier, kind, **data):
        nodes.append({'id': identifier, 'position': {'x': len(nodes) * 220, 'y': 80},
                      'data': {'kind': kind, **data}})

    add('image', 'input')
    add('detect', 'detector', artifact_id=report['detector_artifact'], params={'confidence': .4})
    add('track', 'tracker')
    add('crop', 'object_crop', params={'padding': 0})
    add('classify', 'classifier', artifact_id=report['classifier_artifact'])
    for purpose in ('classification', 'crossing', 'count'):
        definition = report['agent'][purpose]
        params = ({'line': manifest['composition']['line'], 'direction': 'negative'}
                  if purpose == 'crossing' else {})
        add(purpose, 'custom_logic', definition_id=definition['definition_id'],
            definition_version=definition['definition_version'], params=params)
    add('result', 'result')
    # Explicit individual nodes/edges: this fixture is never exposed as a UI template.
    graph = {'name': 'Real public-fruit integration smoke', 'nodes': nodes, 'edges': [
        {'id': f'edge-{index}', 'source': first['id'], 'target': second['id']}
        for index, (first, second) in enumerate(zip(nodes, nodes[1:]))]}
    flow = good(client.post(f'/api/projects/{pid}/pipelines', json=graph))
    save(args.run_dir / 'application-flow.json', flow)
    composition = manifest['composition']
    still = args.fixtures / composition['image_path']
    if 'preview_image_id' not in report:
        image = good(client.post(f'/api/projects/{pid}/images', files={
            'file': (still.name, still.read_bytes(), 'image/png')}))
        report['preview_image_id'] = image['id']
        save(args.run_dir / 'report.json', report)
    preview = good(client.post(f'/api/projects/{pid}/pipelines/{flow["id"]}/preview',
                               json={'image_id': report['preview_image_id']}))
    save(args.run_dir / 'application-preview.json', preview)
    path = args.fixtures / composition['video_path']
    video = good(client.post(f'/api/projects/{pid}/realtime/videos', files={
        'file': (path.name, path.read_bytes(), 'video/x-msvideo')}))
    session = good(client.post(f'/api/projects/{pid}/realtime', json={
        'pipeline_id': flow['id'], 'source': {'kind': 'video', 'video_id': video['id']}}))
    deadline = time.monotonic() + 600
    snapshots = []
    last_frame = None
    while session['status'] in ('starting', 'running', 'stopping'):
        if time.monotonic() > deadline:
            good(client.post(f'/api/realtime/sessions/{session["id"]}/stop'))
            raise RuntimeError('Realtime smoke exceeded timeout; stop requested')
        time.sleep(.2)
        session = good(client.get(f'/api/realtime/sessions/{session["id"]}'))
        result = session.get('last_result')
        if result and result['frame']['frame_id'] != last_frame:
            snapshots.append(result)
            last_frame = result['frame']['frame_id']
    save(args.run_dir / 'realtime-session.json', session)
    save(args.run_dir / 'realtime-sampled-frames.json', snapshots)
    if session['status'] != 'completed':
        raise RuntimeError(f'Realtime failed: {session.get("error")}')
    result = session.get('last_result') or {}
    count = result.get('metrics', {}).get('count', {})
    expected = composition['expected_crossings']
    report['application'] = {'pipeline_id': flow['id'], 'session_id': session['id'],
        'status': session['status'], 'preview_objects': len(preview['objects']),
        'frame_count': result.get('frame', {}).get('frame_id'), 'observed_count': count,
        'expected_composed_crossings': expected,
        'total_matches': count.get('total') == expected['total'],
        'by_class_matches': all(count.get('by_class', {}).get(label) == expected[label]
                                for label in ('apple', 'banana', 'orange'))}
    save(args.run_dir / 'report.json', report)
    print('application:', report['application'], flush=True)
    if (not report['application']['total_matches'] or not report['application']['by_class_matches']
            or report['application']['frame_count'] != composition['frame_count']):
        raise RuntimeError('Flow executed but did not meet composed-video count/class expectations; see report')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures', type=Path, default=REPO / 'data/application-smoke-fixtures')
    parser.add_argument('--run-dir', type=Path, required=True,
                        help='Separate directory under data/application-smoke-runs (resumable)')
    parser.add_argument('--phase', choices=['models', 'agent', 'application', 'all'], default='all')
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    args.fixtures, args.run_dir = args.fixtures.resolve(), args.run_dir.resolve()
    if not args.run_dir.is_relative_to(REPO / 'data/application-smoke-runs'):
        parser.error('--run-dir must be under ignored data/application-smoke-runs')
    if not 1 <= args.epochs <= 20:
        parser.error('smoke epochs must be between 1 and 20')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    from scripts.launch import load_environment
    os.environ.update(load_environment(REPO))
    os.environ['INSPECTFLOW_DATA'] = str(args.run_dir / 'runtime')
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ['MKL_NUM_THREADS'] = '4'
    from fastapi.testclient import TestClient
    from backend import main as api
    manifest = json.loads((args.fixtures / 'manifest.json').read_text())
    report_path = args.run_dir / 'report.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else {
        'scope': 'Tiny public-photo integration smoke; composed video; not industrial accuracy',
        'started_at': time.time(), 'fixture_manifest': str(args.fixtures / 'manifest.json')}
    report['fixture_selection'] = {
        'source_images': len(manifest['images']),
        'excluded': [{'id': item['id'], 'reason': item['classifier_unavailable']}
                     for item in manifest['images'] if item.get('classifier_unavailable')],
        'preprocessing': 'Actual detector crops when prepared; no crop fallback for failed detections',
    }
    with TestClient(api.app) as client:
        if 'project_id' not in report:
            report['project_id'] = good(client.post('/api/projects', json={
                'name': 'Public fruit API smoke'}))['id']
            save(report_path, report)
        try:
            if args.phase in ('models', 'all'):
                models(client, args, report, manifest)
            if args.phase in ('agent', 'all'):
                generate_nodes(client, args, report)
            if args.phase in ('application', 'all'):
                application(client, args, report, manifest)
            report.pop('failure', None)
        except Exception as exc:
            report['failure'] = str(exc)[:2000]
            raise
        finally:
            if 'inference' in report:
                inference = report['inference']
                results = inference['results']
                expected = inference['expected_labels']
                inference['summary'] = {
                    'evaluated': len(results),
                    'correct': sum(row.get('predicted_class') == expected[row['image_id']]
                                   for row in results),
                    'minimum_confidence': min((row.get('confidence', 0) for row in results), default=0),
                    'scope': 'Held-out accepted detector crops; excludes detection failures',
                }
            report['updated_at'] = time.time()
            save(report_path, report)
    print('report:', report_path, flush=True)


if __name__ == '__main__':
    main()
