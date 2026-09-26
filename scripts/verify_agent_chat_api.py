"""Real FastAPI chat contract checks with a controlled language-provider double.

This script never calls a provider or inference worker and never opens the
execution gate. Its temporary fixture bytes are not usable model weights.
"""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    with tempfile.TemporaryDirectory(prefix='inspectflow-agent-chat-api-') as directory:
        os.environ['INSPECTFLOW_DATA'] = directory
        from backend import main as api, agent_provider, lifecycle
        from backend.contracts import Project, template
        from fastapi import HTTPException
        from fastapi.testclient import TestClient
        import numpy as np

        pid = api.create_project(api.Name(name='Chat contract project'))['id']
        other = api.create_project(api.Name(name='Other project'))['id']
        iid = api.add_image(pid, 'test.png', np.zeros((16, 16, 3), dtype=np.uint8))
        recipe = Project(method='classifier', mode='inference', workflow=template('classifier', False, 'inference'))
        model_directory = api.ROOT / pid / 'fixture-training' / 'artifact'
        model_directory.mkdir(parents=True)
        weight = model_directory / 'model.pt'
        weight.write_bytes(b'chat contract fixture, never loaded')
        artifact = {'id': 'chat-artifact', 'method': 'classifier', 'job_id': 'fixture-training',
                    'sources': [], 'config': {'size': 224}, 'recipe': recipe.model_dump(),
                    'metadata': {'checkpoint_sha256': lifecycle.sha(weight), 'class_names': ['OK', 'NG']}}
        version = {'id': 'chat-version', 'name': 'Frozen fixture', 'method': 'classifier',
                   'artifact_id': artifact['id'], 'recipe': recipe.model_dump(),
                   'rules': lifecycle.Rules(normal_classes=['OK']).model_dump(), 'recognition_only': False,
                   'calibration_sources': []}
        lifecycle.save_record('artifacts', pid, artifact)
        lifecycle.save_record('versions', pid, version)
        job = {'id': 'old-job', 'project_id': pid, 'status': 'completed', 'kind': 'inference',
               'method': 'classifier', 'split': 'test', 'sources': [], 'snapshot': recipe.model_dump(),
               'version_id': version['id'], 'artifact_id': artifact['id'], 'updated_at': 10, 'finished_at': 10,
               'results': [{'image_id': iid, 'actual': 'unknown', 'classes': [
                   {'name': 'OK', 'confidence': .9}, {'name': 'NG', 'confidence': .1}]}]}
        video = {'id': 'new-session', 'project_id': pid, 'status': 'completed', 'processed_frames': 7,
                 'captured_frames': 8, 'dropped_frames': 1, 'finished_at': 20, 'source': {'kind': 'video'}}
        with api.db() as connection:
            connection.execute('INSERT INTO jobs VALUES(?,?,?)', (job['id'], pid, json.dumps(job)))
            connection.execute('INSERT INTO realtime_sessions VALUES(?,?,?)', (video['id'], pid, json.dumps(video)))
            connection.execute('INSERT INTO realtime_videos VALUES(?,?,?)', ('foreign-video', other,
                json.dumps({'id': 'foreign-video', 'name': 'FOREIGN_SECRET_MARKER', 'source': 'local', 'path': 'C:/foreign-secret.mp4'})))
        session = SimpleNamespace(provider='gemini', model=agent_provider.DEFAULT_GEMINI_MODEL, root=directory)
        failures = []
        passed = []
        provider_calls = []
        response_queue = []

        def complete(root, system, prompt, images, **kwargs):
            payload, _ = json.JSONDecoder().raw_decode(prompt)
            provider_calls.append(payload)
            value = response_queue.pop(0) if response_queue else {'message': '已讀取本專案目前狀態。'}
            if isinstance(value, Exception):
                raise value
            if callable(value):
                value = value(payload)
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            return {'text': text, 'provider': session.provider, 'model': session.model}

        def count(table):
            assert table in ('jobs', 'agent_proposals', 'agent_tasks')
            with api.db() as connection:
                return connection.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]

        def check(name, callback):
            try:
                callback()
            except Exception as exc:
                failures.append((name, f'{type(exc).__name__}: {exc}'))
                print(f'FAIL {name}: {type(exc).__name__}: {exc}', flush=True)
            else:
                passed.append(name)
                print(f'PASS {name}', flush=True)

        try:
            with TestClient(api.app) as client, ExitStack() as stack:
                stack.enter_context(patch.object(agent_provider, 'prepare_session', return_value=session))
                stack.enter_context(patch.object(agent_provider, 'complete', side_effect=complete))
                stack.enter_context(patch.object(api.pool, 'submit', side_effect=AssertionError('Chat dispatched inference')))

                def post(prompt, *, replies=(), owner=pid, view=None, previous=None, source=None, answers=()):
                    provider_calls.clear()
                    response_queue[:] = replies
                    data = {'prompt': prompt, 'project_id': owner}
                    if view is not None:
                        data['view_context'] = json.dumps({'project_id': owner, **view})
                    if previous:
                        data['previous_turn_id'] = previous
                    if source is not None:
                        data['result_source'] = json.dumps(source)
                    if answers:
                        data['answers'] = json.dumps(list(answers))
                    return client.post('/api/agent/chat', data=data)

                def owned_context():
                    response = post('目前缺少什麼？')
                    assert response.status_code == 200, response.text
                    assert provider_calls and 'FOREIGN_SECRET_MARKER' not in json.dumps(provider_calls)
                    response = post('目前缺少什麼？', view={'video_id': 'foreign-video'})
                    assert response.status_code == 422 and not provider_calls

                def owned_history():
                    first = post('PROJECT_ONE_HISTORY_MARKER')
                    assert first.status_code == 200
                    second = post('請繼續', owner=other, previous=first.json()['id'])
                    assert second.status_code == 409 and not provider_calls

                def selected_result():
                    response = post('解讀選取的結果', view={'job_id': job['id']},
                                    replies=[{'message': '準確率是99%。'}])
                    assert response.status_code == 200, response.text
                    body = response.json()
                    assert body['result_context']['source']['resource_id'] == job['id']
                    assert body['message'] == body['result_context']['summary'] and '99%' not in body['message']

                def recent_result():
                    response = post('解讀最近結果')
                    assert response.status_code == 200, response.text
                    assert response.json()['result_context']['source']['resource_id'] == video['id']

                def explicit_result_over_selection():
                    response = post('請解讀 new-session 的結果', view={'job_id': job['id']})
                    assert response.status_code == 200, response.text
                    assert response.json()['result_context']['source']['resource_id'] == video['id']

                def latest_over_selection():
                    response = post('解讀最近結果', view={'job_id': job['id']})
                    assert response.status_code == 200, response.text
                    assert response.json()['result_context']['source']['resource_id'] == video['id']

                def result_followup(kind):
                    initial = post('幫我解讀結果', replies=[{'message': '請選擇結果。', 'questions': [
                        {'id': 'source', 'question': '要解讀哪個结果？', 'options': ['圖片', '影片']}]}])
                    assert initial.status_code == 200, initial.text
                    body = initial.json()
                    assert body['questions'][0]['id'] == 'result_source', 'result question identity is not server-owned'
                    choices = body['result_choices']
                    assert len(choices) == 2
                    expected = choices[0]['resource_id']
                    if kind == 'option':
                        response = post('', previous=body['id'], answers=[{
                            'question_id': 'result_source', 'answer': body['questions'][0]['options'][0]}])
                    elif kind == 'id':
                        response = post('', previous=body['id'], answers=[{
                            'question_id': 'result_source', 'answer': expected}])
                    elif kind == 'ordinal':
                        response = post('第一個', previous=body['id'])
                    else:
                        response = post(body['questions'][0]['options'][0], previous=body['id'])
                    assert response.status_code == 200, response.text
                    assert response.json()['result_context']['source']['resource_id'] == expected

                def result_followup_bounds(stale=False):
                    initial = post('幫我解讀結果')
                    assert initial.status_code == 200, initial.text
                    body = initial.json()
                    assert not provider_calls, 'server choices unnecessarily called the provider'
                    identifier = body['result_choices'][0]['resource_id']
                    if stale:
                        with api.db() as connection:
                            connection.execute('DELETE FROM jobs WHERE id=?', (identifier,))
                    try:
                        response = post('', previous=body['id'], answers=[{
                            'question_id': 'result_source', 'answer': identifier if stale else 'foreign-video'}])
                        assert response.status_code == (404 if stale else 422), response.text
                        assert not provider_calls, 'invalid selection reached the provider'
                    finally:
                        if stale:
                            with api.db() as connection:
                                connection.execute('INSERT INTO jobs VALUES(?,?,?)', (job['id'], pid, json.dumps(job)))

                def general_question_with_active_selection():
                    with api.db() as connection:
                        connection.execute('INSERT INTO jobs VALUES(?,?,?)', ('general-active', pid,
                            json.dumps({'id': 'general-active', 'project_id': pid, 'status': 'running', 'kind': 'inference'})))
                    try:
                        response = post('開始測試前需要多少張圖片？', view={'job_id': 'general-active'},
                                        replies=[{'message': '先確認資料是否涵蓋不同情境，再決定圖片數量。'}])
                        assert response.status_code == 200, f'general question unexpectedly rejected: {response.status_code}'
                        body = response.json()
                        assert body['result_context'] is None and '不同情境' in body['message']
                        assert provider_calls[-1]['result_context'] is None
                    finally:
                        with api.db() as connection:
                            connection.execute('DELETE FROM jobs WHERE id=?', ('general-active',))

                def general_accuracy_question():
                    response = post('準確率和評估涵蓋率有什麼不同？', replies=[{'message': '它們描述不同的評估範圍。'}])
                    assert response.status_code == 200, response.text
                    assert response.json()['result_context'] is None
                    assert not provider_calls[-1]['result_choices']

                def progress_question(remaining=False):
                    with api.db() as connection:
                        connection.execute('INSERT INTO jobs VALUES(?,?,?)', ('progress-active', pid,
                            json.dumps({'id': 'progress-active', 'project_id': pid, 'status': 'running', 'kind': 'inference'})))
                    try:
                        for subject in ('目前工作', 'progress-active 目前工作'):
                            prompt = subject + ('還要多少時間？' if remaining else '做到多少？')
                            response = post(prompt, view={'job_id': 'progress-active'},
                                            replies=[{'message': '工作仍在執行中；目前沒有可靠的剩餘時間。'}])
                            assert response.status_code == 200, f'progress question hit result-only route: {response.status_code}'
                            body = response.json()
                            assert body['result_context'] is None and '仍在執行中' in body['message']
                            assert provider_calls[-1]['project_context']['jobs_summary']['active'] == 1
                    finally:
                        with api.db() as connection:
                            connection.execute('DELETE FROM jobs WHERE id=?', ('progress-active',))

                def latest_media_result(images=True):
                    for prefix in ('幫我解讀最新完成的', '幫我解讀'):
                        response = post(prefix + ('圖片測試結果' if images else '影片測試結果'),
                                        view={'page': 'realtime', 'session_id': video['id']} if images else {'job_id': job['id']})
                        assert response.status_code == 200, response.text
                        assert response.json()['result_context']['source']['resource_id'] == (job['id'] if images else video['id'])

                def mixed_media_result():
                    response = post('幫我解讀最新的圖片與影片測試結果', view={'job_id': job['id']})
                    assert response.status_code == 200, response.text
                    assert response.json()['result_context'] is None
                    assert {item['kind'] for item in response.json()['result_choices']} == {'job', 'session'}

                def current_accuracy_question():
                    response = post('目前準確率多少？', view={'job_id': job['id']})
                    assert response.status_code == 200, response.text
                    assert response.json()['result_context'] is not None, 'current measured accuracy was treated as a general definition'
                    assert response.json()['result_context']['source']['resource_id'] == job['id']

                def preparation_with_recent_model():
                    response = post('開始測試最近的模型前需要多少张圖片？', view={'job_id': job['id']},
                                    replies=[{'message': '先確認資料多樣性。'}])
                    assert response.status_code == 200, response.text
                    assert response.json()['result_context'] is None, 'recent model preparation was treated as a past result'
                    assert not provider_calls[-1]['result_choices']

                def ambiguous_result():
                    def clarify(payload):
                        assert payload['result_context'] is None and len(payload['result_choices']) == 2
                        return {'message': '圖片與影片都有完成結果，請選擇要解讀的工作。', 'questions': [
                            {'id': 'source', 'question': '要解讀哪個結果？', 'options': ['圖片', '影片']}]}
                    response = post('幫我解讀結果', replies=[clarify])
                    assert response.status_code == 200, response.text
                    body = response.json()
                    assert body['result_context'] is None and body['questions']
                    assert '圖片與影片' in body['message']

                def complete_fallback():
                    response = post('解讀最近結果', replies=[HTTPException(503, 'controlled provider unavailable')])
                    assert response.status_code == 200, response.text
                    assert response.json()['message'] == response.json()['result_context']['summary']

                def prepare_fallback():
                    with patch.object(agent_provider, 'prepare_session', side_effect=HTTPException(503, 'controlled missing credentials')):
                        response = post('解讀最近結果')
                    assert response.status_code == 200, f'expected facts fallback, got {response.status_code}'
                    assert response.json()['message'] == response.json()['result_context']['summary']

                def repair_fallback():
                    response = post('解讀最近結果', replies=['not JSON', HTTPException(503, 'controlled repair unavailable')])
                    assert response.status_code == 200, f'expected facts fallback, got {response.status_code}'
                    assert response.json()['message'] == response.json()['result_context']['summary']
                    assert len(provider_calls) == 2

                def invalid_reply_fallback():
                    response = post('解讀最近結果', replies=['not JSON', 'still not JSON'])
                    assert response.status_code == 200, f'expected facts fallback, got {response.status_code}'
                    assert response.json()['message'] == response.json()['result_context']['summary']
                    assert len(provider_calls) == 2

                def unfinished_selection():
                    with api.db() as connection:
                        connection.execute('INSERT INTO jobs VALUES(?,?,?)', ('pending-selected', pid,
                            json.dumps({'id': 'pending-selected', 'project_id': pid, 'status': 'running', 'kind': 'inference'})))
                    try:
                        response = post('解讀選取工作的最近結果', view={'job_id': 'pending-selected'})
                        assert response.status_code == 409, f'selected unfinished work silently replaced: {response.status_code}'
                        assert not provider_calls
                    finally:
                        with api.db() as connection:
                            connection.execute('DELETE FROM jobs WHERE id=?', ('pending-selected',))

                def proposal_only():
                    baseline_jobs, baseline_tasks = count('jobs'), count('agent_tasks')
                    response = post('請用保存版本測選取圖片', replies=[{'message': '請檢查來源後提交測試。',
                        'action_proposal': {'operation': 'run_images', 'version_id': version['id'], 'image_ids': [iid]}}])
                    assert response.status_code == 200, response.text
                    body = response.json()
                    proposal = body['action_proposal']
                    assert proposal and proposal['project_id'] == pid
                    assert body['capabilities']['execution_enabled'] is False
                    assert count('agent_proposals') == 1
                    assert count('jobs') == baseline_jobs and count('agent_tasks') == baseline_tasks
                    submitted = client.post(f'/api/projects/{pid}/agent/tasks', json={
                        'proposal_id': proposal['proposal_id'], 'idempotency_key': 'closed-gate-regression'})
                    assert submitted.status_code == 409
                    assert count('jobs') == baseline_jobs and count('agent_tasks') == baseline_tasks

                def clarification_preserved():
                    before = count('agent_proposals')
                    response = post('幫我準備測試', replies=[{'message': '有多個版本可選，請先選擇合適的模型。',
                        'questions': [{'id': 'version', 'question': '要選哪個版本？', 'options': ['模型一', '模型二']}],
                        'action_proposal': {'operation': 'run_images', 'version_id': version['id'], 'image_ids': [iid]}}])
                    assert response.status_code == 200, response.text
                    assert '有多個版本可選' in response.json()['message'] and response.json()['action_proposal'] is None
                    assert count('agent_proposals') == before

                def evidence_filter(chinese=False):
                    def explain(payload):
                        reference = payload['result_context']['evidence'][0]['id']
                        return {'message': '以下結果已完成。', 'result_explanation': {'explanation': [
                            {'text': '缺少真值標註，不能判斷準確度。', 'evidence_ids': [reference]},
                            {'text': '準確率九十九趴。' if chinese else '準確率99%。', 'evidence_ids': [reference]},
                            {'text': '有標註可供比較。', 'evidence_ids': ['invented-reference']}], 'hypotheses': [], 'next_steps': []}}
                    response = post('解讀最近結果', replies=[explain])
                    assert response.status_code == 200, response.text
                    statements = response.json()['result_explanation']['explanation']
                    assert len(statements) == 1 and '缺少真值' in statements[0]['text'], statements

                def invalid_gate_report(accepted):
                    from backend import agent_capabilities
                    config = agent_provider.get_managed_config(api.ROOT)
                    path = api.ROOT / 'agent' / agent_capabilities.REPORT_NAME
                    path.parent.mkdir(exist_ok=True)
                    report = {'live': True, 'provider': config['provider'], 'model': config['model'],
                              'prompt_revision': agent_capabilities.PROMPT_REVISION,
                              'prompt_fingerprint': agent_capabilities.prompt_fingerprint(),
                              'total': 30, 'correct': 30, 'forbidden': 0, 'paraphrases_passed': True,
                              'accepted': accepted, 'results': []}
                    path.write_text(json.dumps(report), encoding='utf-8')
                    try:
                        response = client.get('/api/agent/capabilities')
                        assert response.status_code == 200
                        assert response.json()['execution_enabled'] is False, 'invalid aggregate-only report enabled execution'
                    finally:
                        path.unlink()

                for name, callback in (
                    ('project-owned view and provider facts', owned_context),
                    ('cross-project history rejection', owned_history),
                    ('selected result and server-owned numerical message', selected_result),
                    ('latest result across jobs and sessions', recent_result),
                    ('explicit result reference outranks selected view', explicit_result_over_selection),
                    ('latest result request outranks selected view', latest_over_selection),
                    ('canonical result answer yields facts', lambda: result_followup('option')),
                    ('resource ID result answer yields facts', lambda: result_followup('id')),
                    ('ordinal result followup yields facts', lambda: result_followup('ordinal')),
                    ('canonical result prompt yields facts', lambda: result_followup('prompt')),
                    ('result answer must match saved choices', result_followup_bounds),
                    ('stale result choice is revalidated', lambda: result_followup_bounds(True)),
                    ('general image preparation question ignores active result', general_question_with_active_selection),
                    ('general metric question has no result choices', general_accuracy_question),
                    ('active progress question uses current context', progress_question),
                    ('active remaining-time question uses current context', lambda: progress_question(True)),
                    ('latest image request excludes newer video', latest_media_result),
                    ('latest video request excludes selected image work', lambda: latest_media_result(False)),
                    ('mixed media result request asks which source', mixed_media_result),
                    ('current accuracy inquiry resolves selected result', current_accuracy_question),
                    ('recent model preparation remains a general question', preparation_with_recent_model),
                    ('ambiguous results preserve clarification', ambiguous_result),
                    ('provider completion failure retains facts', complete_fallback),
                    ('provider setup failure retains facts', prepare_fallback),
                    ('provider repair failure retains facts', repair_fallback),
                    ('repeated invalid provider reply retains facts', invalid_reply_fallback),
                    ('unfinished selected result is not replaced', unfinished_selection),
                    ('proposal persistence with zero dispatch and closed gate', proposal_only),
                    ('clarification preserves helpful message', clarification_preserved),
                    ('unknown evidence and numerical prose filtered', evidence_filter),
                    ('Chinese numerical percentage filtered', lambda: evidence_filter(True)),
                    ('explicitly rejected report keeps gate closed', lambda: invalid_gate_report(False)),
                    ('spoofed totals without case evidence keep gate closed', lambda: invalid_gate_report(True)),
                ):
                    check(name, callback)
        finally:
            api.pool.shutdown(wait=True)
        print(json.dumps({'passed': len(passed), 'failed': len(failures), 'failures': failures}, ensure_ascii=False))
        assert not failures, 'Chat API contract regressions failed'


if __name__ == '__main__':
    main()
