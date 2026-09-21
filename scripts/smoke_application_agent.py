"""Opt-in real chat -> editable Application -> saved pipeline -> video smoke.

Reuses a previous smoke's actual trained models in a fresh copied runtime.
Calls the configured Agent provider (paid quota), never a fixed flow template.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.smoke_application_flow import good, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-run-dir', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--fixtures', type=Path, default=REPO / 'data/application-smoke-fixtures')
    args = parser.parse_args()
    source, target = args.model_run_dir.resolve(), args.run_dir.resolve()
    allowed = REPO / 'data/application-smoke-runs'
    if not source.is_relative_to(allowed) or not target.is_relative_to(allowed) or target.exists():
        parser.error('model-run-dir must be an existing smoke run; run-dir must be a new directory under data/application-smoke-runs')
    previous = json.loads((source / 'report.json').read_text())
    manifest = json.loads((args.fixtures / 'manifest.json').read_text())
    target.mkdir(parents=True)
    shutil.copytree(source / 'runtime', target / 'runtime')
    from scripts.launch import load_environment
    os.environ.update(load_environment(REPO))
    os.environ['INSPECTFLOW_DATA'] = str(target / 'runtime')
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ['MKL_NUM_THREADS'] = '4'
    from fastapi.testclient import TestClient
    from backend import main as api
    from backend.application_nodes import standard_definitions
    from backend.pipeline_runtime import validate_graph

    pid = previous['project_id']
    # The clone contains earlier experimental Agent nodes. This smoke exercises
    # the newly prepared library with its public names, not hand-authored edges.
    names = [d['name'] for d in standard_definitions()]
    composition = manifest['composition']
    prompt = ('請幫我直接建立 Application 應用流程，用目前專案已訓練的偵測與分類模型，'
              '先偵測、追蹤產品再逐件裁切分類，產品從左往右穿過計數線後依分類累積數量。'
              f'請使用節點庫的 {"、".join(names)}，分類預設門檻 0.8，依模型實際類別分流，'
              '低信心保留 UNKNOWN。同一產品反覆穿線只算一次，不建立訓練流程，不呼叫相機。'
              f'偵測信心門檻 0.4，計數線是正規化座標 {json.dumps(composition["line"])}。')
    report = {'scope': 'Actual Agent graph and actual trained models; composed public-photo video, not industrial accuracy',
              'project_id': pid, 'model_run_dir': str(source), 'started_at': time.time()}
    with TestClient(api.app) as client:
        try:
            print('Requesting an Application graph from the configured Agent...', flush=True)
            reply = good(client.post('/api/agent/chat', data={'project_id': pid, 'prompt': prompt}))
            save(target / 'agent-reply.json', reply)
            plan = reply.get('application_plan')
            if not plan or not plan['ready'] or reply.get('plan'):
                raise RuntimeError('Agent did not produce a ready Application proposal; inspect agent-reply.json')
            graph = {key: plan[key] for key in ('name', 'nodes', 'edges')}
            order = validate_graph(graph)
            kinds = [n['data']['kind'] for n in order]
            for kind in ('detector', 'tracker', 'object_crop', 'classifier'):
                if kind not in kinds:
                    raise RuntimeError('Agent omitted requested ' + kind)
            custom_ids = {n['data'].get('definition_id') for n in order if n['data']['kind'] == 'custom_logic'}
            if custom_ids != {d['id'] for d in standard_definitions()}:
                raise RuntimeError('Agent did not use the requested editable library nodes')
            pipeline = good(client.post(f'/api/projects/{pid}/pipelines', json=graph))
            save(target / 'application-flow.json', pipeline)
            count_id = next(n['id'] for n in order if n['data'].get('definition_id') == 'application-product-count')
            path = args.fixtures / composition['video_path']
            video = good(client.post(f'/api/projects/{pid}/realtime/videos', files={
                'file': (path.name, path.read_bytes(), 'video/x-msvideo')}))
            session = good(client.post(f'/api/projects/{pid}/realtime', json={
                'pipeline_id': pipeline['id'], 'source': {'kind': 'video', 'video_id': video['id']}}))
            deadline = time.monotonic() + 600
            while session['status'] in ('starting', 'running', 'stopping'):
                if time.monotonic() > deadline:
                    good(client.post(f'/api/realtime/sessions/{session["id"]}/stop'))
                    raise RuntimeError('Realtime timed out')
                time.sleep(.2)
                session = good(client.get(f'/api/realtime/sessions/{session["id"]}'))
            save(target / 'realtime-session.json', session)
            metrics = (session.get('last_result') or {}).get('metrics', {}).get(count_id, {})
            report.update(provider=reply['provider'], model=reply['model'],
                          node_kinds=kinds, pipeline_id=pipeline['id'], status=session['status'],
                          processed_frames=session['processed_frames'], metrics=metrics)
            expected = composition['expected_crossings']
            if session['status'] != 'completed':
                raise RuntimeError(session.get('error') or 'Realtime failed')
            if (session['processed_frames'] != composition['frame_count']
                    or metrics.get('total') != expected['total']
                    or any(metrics.get('by_class', {}).get(label) != expected[label]
                           for label in ('apple', 'banana', 'orange'))):
                raise RuntimeError('Actual count/class metrics do not match the composed-video expectation')
            report['passed'] = True
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        except Exception as exc:
            report.update(passed=False, error=str(exc)[:2000])
            raise
        finally:
            report['finished_at'] = time.time()
            save(target / 'report.json', report)


if __name__ == '__main__':
    main()
