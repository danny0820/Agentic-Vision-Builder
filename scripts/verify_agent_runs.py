"""Verify multi-step Agent runs on a cold, temporary data directory.

Default mode replaces Gemini with a scripted model and checks the run
protocol end to end: plan, server and browser steps, a failed step followed by
a correction, a handoff, the final reply and the Gemini function-response
rules (one response per call, same ids and order). It then checks run control
in-process: replies held back until results are read, hard call/step limits,
queued pause/cancel, connection timeouts, what 繼續 runs after your pause, a
page reload mid-run, tool crashes, the project a run is bound to, readable
timeline text, what reaches the model and what handoff results report.

`--live` sends real requests to Gemini (needs GEMINI_API_KEY in the
environment or .env). The browser is simulated, so this checks the model,
tool protocol and token usage, not the visual UI.
"""
import argparse
import dataclasses
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def load_key():
    if os.environ.get('GEMINI_API_KEY'):
        return
    env = PROJECT / '.env'
    if env.exists():
        for line in env.read_text(encoding='utf-8').splitlines():
            if line.startswith('GEMINI_API_KEY=') and line.split('=', 1)[1].strip():
                os.environ['GEMINI_API_KEY'] = line.split('=', 1)[1].strip()


def browser_result(pending):
    """Plausible results for the commands a real workbench would execute."""
    name, args = pending['name'], pending['args']
    if name == 'flow.apply_recipe':
        chain = [node['data']['kind'] for node in args['train_workflow']['nodes']]
        return {'ok': True, 'summary': f'已套用流程草稿（{len(chain)} 個節點）', 'data': {'chain': chain, 'dirty': True}}
    if name == 'flow.validate':
        return {'ok': True, 'summary': '流程接線通過驗證', 'data': {'valid': True}}
    if name == 'ui.read_view':
        return {'ok': True, 'summary': '已讀取畫面', 'data': {'page': 'agent', 'dirty': False}}
    return {'ok': True, 'summary': f'{name} 完成', 'data': {}}


def drive(http, project_id, conversation, message, *, timeout=240, on_command=browser_result, verbose=True):
    response = http.post('/api/agent/runs', data={'message': message, 'conversation_id': conversation,
                                                  'project_id': project_id, 'view': json.dumps({'page': 'agent'})})
    assert response.status_code == 200, response.text
    run_id, seq, deadline = response.json()['id'], 0, time.time() + timeout
    while time.time() < deadline:
        batch = http.get(f'/api/agent/runs/{run_id}/events', params={'after': seq, 'wait': 10}).json()
        for event in batch['events']:
            seq, kind, data = event['seq'], event['type'], event['data']
            if kind == 'step' and data['status'] in ('done', 'failed') and verbose:
                print(f'  [{data["status"]}] {data["tool"]}: {data["describe"]} — {data["summary"] or data["error"]}')
            elif kind == 'client_command':
                result = on_command(data)
                posted = http.post(f'/api/agent/runs/{run_id}/client-result', json={'step_id': data['step_id'], **result})
                assert posted.status_code == 200, posted.text
            elif kind == 'handoff':
                if verbose:
                    print(f'  [handoff] {data["target"]}: {data["message"]}')
                http.post(f'/api/agent/runs/{run_id}/handoff', json={'step_id': data['step_id'], 'outcome': 'done'})
            elif kind == 'question':
                if verbose:
                    print(f'  [question] {data["question"]} → {data["options"][0]}')
                http.post(f'/api/agent/runs/{run_id}/answer', json={'step_id': data['step_id'], 'answer': data['options'][0]})
        if batch['status'] in ('completed', 'failed', 'cancelled', 'interrupted'):
            return http.get(f'/api/agent/runs/{run_id}').json()
    raise AssertionError('Agent 任務逾時')


def scripted(http, project_id):
    from backend import agent_gemini

    recipe = {'method': 'patchcore', 'summary': '以正常樣本建立刮傷外觀檢測', 'processing': [{'kind': 'clahe'}]}
    script = [
        [('plan.set', {'todos': ['建立流程', '檢查接線', '保存草稿'],
                       'analysis': {'observations': ['只有正常樣本'], 'decision': '選用 PatchCore'}}),
         ('flow.apply_recipe', {'reason': '建立流程', 'todo': 0, 'recipe': recipe}),
         ('context.images', {'reason': '讀取圖片', 'todo': 0, 'limit': 99})],
        [('context.images', {'reason': '改用合法數量', 'todo': 0, 'limit': 5}),
         ('flow.validate', {'reason': '檢查接線', 'todo': 1})],
        [('ui.handoff', {'reason': '請你保存', 'todo': 2, 'target': 'project.save', 'message': '請按儲存草稿保存流程'})],
        [('respond', {'message': '流程草稿已建立並保存。', 'suggestions': ['上傳訓練圖片']})],
    ]
    seen = []

    def fake(session, *, system, contents, declarations, allowed=None, **_):
        seen.append(json.loads(json.dumps(contents)))
        calls = script.pop(0)
        parts = [{'functionCall': {'id': f'c{len(seen)}-{index}', 'name': name, 'args': args},
                  **({'thoughtSignature': 'sig'} if index == 0 else {})} for index, (name, args) in enumerate(calls)]
        return agent_gemini.GeminiTurn(
            content={'role': 'model', 'parts': parts},
            calls=[{'id': part['functionCall']['id'], 'name': name, 'args': args}
                   for part, (name, args) in zip(parts, calls)],
            thoughts='scripted', usage={'prompt': 12000, 'cached': 10000, 'output': 80, 'thoughts': 40, 'total': 12120})

    agent_gemini.generate = fake
    snapshot = drive(http, project_id, 'verify-scripted-run', '幫我建立刮傷檢測流程並保存')
    steps = [(step['tool'], step['status']) for step in snapshot['steps']]
    assert snapshot['status'] == 'completed', snapshot['error']
    assert ('context.images', 'failed') in steps, steps
    recovered = [step for step in snapshot['steps'] if step['recovery']]
    assert recovered and recovered[0]['tool'] == 'context.images', steps
    assert snapshot['analysis']['decision'] == '選用 PatchCore', snapshot.get('analysis')
    assert snapshot['final']['message'] == '流程草稿已建立並保存。'
    # Gemini rule: one functionResponse per call, same ids, same order.
    responses = seen[1][-1]['parts']
    assert [part['functionResponse']['id'] for part in responses] == ['c1-0', 'c1-1', 'c1-2'], responses
    assert responses[2]['functionResponse']['response']['ok'] is False
    # Browser data reaches the model, UI-only keys and raw ids do not.
    assert 'thoughtSignature' in seen[1][-2]['parts'][0], 'thought signature was not preserved'
    # Browser commands and handoffs name the run's project so a switched page can refuse them.
    events = http.get(f'/api/agent/runs/{snapshot["id"]}/events', params={'after': 0, 'wait': 0}).json()['events']
    bound = [event['data'].get('project_id') for event in events if event['type'] in ('client_command', 'handoff')]
    assert bound and set(bound) == {project_id}, bound
    print(f'scripted run ok: {len(steps)} steps, usage {snapshot["usage"]["effective"]} effective tokens')


# ---------------------------------------------------------------------------
# In-process protocol checks

class FakeGemini:
    """Scripted Gemini: the `#tag` in a run's request picks the turns it replays."""

    USAGE = {'prompt': 100, 'cached': 0, 'output': 10, 'thoughts': 0}

    def __init__(self):
        self.scenarios = {}

    def add(self, tag, turns, gate=None, ids=False):
        """`ids` names every call, as Gemini 3 does; otherwise calls carry no id."""
        self.scenarios[tag] = {'turns': list(turns), 'gate': gate, 'seen': [], 'entered': threading.Event(),
                               'ids': ids}

    def seen(self, tag, call):
        return self.scenarios[tag]['seen'][call]

    def entered(self, tag):
        return self.scenarios[tag]['entered'].is_set()

    def __call__(self, session, *, system, contents, declarations, allowed=None, **_):
        from backend import agent_gemini

        request = contents[0]['parts'][0]['text'].rsplit('[使用者需求]', 1)[-1]
        scenario = self.scenarios[re.search(r'#([\w-]+)', request)[1]]
        scenario['seen'].append(json.loads(json.dumps(contents)))
        scenario['entered'].set()
        if scenario['gate'] is not None:
            scenario['gate'].wait(20)
        # Out of turns: a reply that always fails validation (too long).
        calls = scenario['turns'].pop(0) if scenario['turns'] else [('respond', {'message': '太長' * 1000})]
        ids = [f'c{len(scenario["seen"])}-{index}' if scenario['ids'] else None for index in range(len(calls))]
        parts = [{'functionCall': {**({'id': id_} if id_ else {}), 'name': name, 'args': args}}
                 for id_, (name, args) in zip(ids, calls)]
        return agent_gemini.GeminiTurn(content={'role': 'model', 'parts': parts},
                                       calls=[{'id': id_, 'name': name, 'args': args}
                                              for id_, (name, args) in zip(ids, calls)],
                                       usage=dict(self.USAGE))


class Records(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


def wait_for(predicate, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.05)
    raise AssertionError('等待逾時')


def protocol(http, project_id):
    from backend import agent_gemini, agent_runs, labeling, main as service
    from backend.agent_tools import registry

    fake = FakeGemini()
    agent_gemini.generate = fake
    other = http.post('/api/projects', json={'name': '另一個專案'}).json()['id']

    def start(project, conversation, message):
        return agent_runs.start(project, conversation, message, agent_runs.RunView(), False, [])['id']

    def load(run_id):
        return agent_runs._load(run_id)[0]

    def settled(run_id, *statuses, timeout=15):
        return wait_for(lambda: (run := load(run_id))['status'] in statuses and run, timeout)

    def post_client(run_id, step_id, **body):
        return agent_runs.resolve_client(run_id, agent_runs.ClientResult(step_id=step_id, **body))

    def reply(tag, call, index=0):
        """The function response Gemini received for call `index` of the previous turn."""
        return fake.seen(tag, call)[-1]['parts'][index]['functionResponse']['response']

    def answered(tag, call):
        """Every response to the previous turn, after checking Gemini's rule:
        one per call, with the same ids, names and order."""
        contents = fake.seen(tag, call)
        calls = [part['functionCall'] for part in contents[-2]['parts']]
        responses = [part['functionResponse'] for part in contents[-1]['parts']]
        assert ([(item.get('id'), item['name']) for item in calls]
                == [(item.get('id'), item['name']) for item in responses]), (calls, responses)
        return [item['response'] for item in responses]

    # A reply written in the same turn as a question or a read waits for its result.
    fake.add('respond-wait', [
        [('ask_user', {'reason': '確認方法', 'question': '要用哪個方法？', 'options': ['A', 'B']}),
         ('respond', {'message': '我先照預設方法 A 進行。'})],
        [('context.projects', {'reason': '查專案'}), ('respond', {'message': '寫在讀取之前'})],
        [('plan.set', {'todos': ['改用 B']}), ('respond', {'message': '好的，改用 B。'})],
    ])
    run_id = start(None, 'verify-respond-wait', '#respond-wait')
    agent_runs.resolve_answer(run_id, agent_runs.Answer(
        step_id=settled(run_id, 'awaiting_user')['pending']['step_id'], answer='B'))
    run = settled(run_id, 'completed', 'failed')
    assert run['final']['message'] == '好的，改用 B。' and run['model_calls'] == 3, (run['final'], run['model_calls'])
    assert reply('respond-wait', 1) == {'ok': True, 'result': {'answer': 'B'}}, reply('respond-wait', 1)
    assert reply('respond-wait', 1, 1)['ok'] is False and reply('respond-wait', 2, 1)['ok'] is False
    # The reply is the plan's last step when only it is left.
    assert [item['status'] for item in run['todos']] == ['done'], run['todos']
    print('replies wait for answers and reads: ok')

    # Limits are hard: oversized turns are cut and a reply that never validates ends the run.
    saved = agent_runs.MAX_MODEL_CALLS
    agent_runs.MAX_MODEL_CALLS = 4
    try:
        fake.add('limits', [[('context.projects', {'reason': f'第 {index} 次'})
                             for index in range(agent_runs.MAX_BATCH_CALLS + 2)]])
        run = settled(start(None, 'verify-limits', '#limits'), 'completed', 'failed', timeout=30)
    finally:
        agent_runs.MAX_MODEL_CALLS = saved
    assert run['status'] == 'completed' and run['final']['message'].startswith('這次任務已用完'), run['final']
    assert run['model_calls'] == 4 + agent_runs.MAX_FINAL_ATTEMPTS - 1, run['model_calls']
    assert sum(step['tool'] == 'context.projects' for step in run['steps']) == agent_runs.MAX_BATCH_CALLS
    cut = [part['functionResponse']['response'] for part in fake.seen('limits', 1)[-1]['parts']]
    assert len(cut) == agent_runs.MAX_BATCH_CALLS + 2 and sum(not item['ok'] for item in cut) == 2, cut
    print(f'hard limits: ok ({run["model_calls"]} model calls)')

    # Pause/cancel during a Gemini call: reported as pending, cancel wins, no worker waits.
    gate = threading.Event()
    fake.add('cancel-wins', [[('respond', {'message': '不應送出'})]], gate=gate)
    run_id = start(None, 'verify-cancel-wins', '#cancel-wins')
    wait_for(lambda: fake.entered('cancel-wins'))
    snapshot = agent_runs.cancel(run_id)
    assert snapshot['status'] == 'running' and snapshot['control_pending'] == 'cancel', snapshot
    assert agent_runs.pause(run_id)['control_pending'] == 'cancel'
    gate.set()
    run = settled(run_id, 'cancelled', 'paused', 'completed')
    assert run['status'] == 'cancelled' and agent_runs.snapshot(run)['control_pending'] is None, run['status']
    gate = threading.Event()
    # The reply written while the pause waited is answered unrun on 繼續.
    fake.add('slow', [[('respond', {'message': '暫停前寫好的回覆'})], [('respond', {'message': '慢的完成'})]],
             gate=gate)
    fake.add('fast', [[('respond', {'message': '快的完成'})]])
    slow = start(None, 'verify-slow-run', '#slow')
    wait_for(lambda: fake.entered('slow'))
    for _ in range(5):
        snapshot = agent_runs.pause(slow)
    assert snapshot['control_pending'] == 'pause', snapshot
    fast = start(None, 'verify-fast-run', '#fast')
    assert settled(fast, 'completed', timeout=5)['final']['message'] == '快的完成'
    gate.set()
    assert settled(slow, 'paused')['pause']['reason'] == 'user'
    agent_runs.resume(slow)
    assert settled(slow, 'completed')['final']['message'] == '慢的完成'
    assert answered('slow', 1)[0]['error'] == agent_runs.PAUSED_NOT_RUN, answered('slow', 1)
    agent_runs._queue_control(fast, 'cancel')
    agent_runs._advance_safe(fast)
    assert load(fast)['status'] == 'completed', 'a stale cancel changed a finished run'
    agent_runs._queue_control('verify-queue', 'cancel')
    agent_runs._queue_control('verify-queue', 'pause')
    assert agent_runs._take_control('verify-queue', only='pause') is None
    assert agent_runs._take_control('verify-queue') == 'cancel'
    print('queued pause/cancel: ok')

    # Connection timeouts: a stale watcher decision is ignored; taking over makes the pause yours.
    fake.add('timeouts', [[('ui.read_view', {'reason': '看畫面'})], [('ui.read_view', {'reason': '再看一次'})],
                          [('respond', {'message': '畫面確認完成'})]])
    run_id = start(None, 'verify-timeouts', '#timeouts')
    first = settled(run_id, 'awaiting_client')['pending']
    post_client(run_id, first['step_id'], ok=True, summary='已讀取畫面')
    second = wait_for(lambda: (pending := load(run_id)['pending']) and pending['step_id'] != first['step_id']
                      and pending)
    agent_runs._pause(run_id, 'client_timeout', expect=(first['step_id'], first['issued_at']))
    assert load(run_id)['status'] == 'awaiting_client', 'a stale timeout paused the run'
    agent_runs._pause(run_id, 'client_timeout', expect=(second['step_id'], second['issued_at']))
    run = load(run_id)
    assert run['status'] == 'paused' and run['pause']['reason'] == 'client_timeout', run['pause']
    agent_runs.pause(run_id)
    assert load(run_id)['pause']['reason'] == 'user'
    events = agent_runs._events_after(run_id, run['seq'])
    assert any(event['type'] == 'status' and event['data']['pause']['reason'] == 'user' for event in events), events
    post_client(run_id, second['step_id'], ok=False, error='你暫停了 Gemini，這一步沒有完成')
    run = load(run_id)
    assert run['status'] == 'paused' and run['pending'] is None and run['pause']['resume_status'] == 'running'
    agent_runs.resume(run_id)
    assert settled(run_id, 'completed')['final']['message'] == '畫面確認完成'
    print('connection timeouts and take-over: ok')

    # 繼續 after your pause or take-over: what Gemini chose before it is answered
    # unrun (no browser command is sent again) and the run goes back to Gemini
    # with the note to read the screen first. A connection pause re-sends its
    # command; a question still waits for your answer.
    edits = [('flow.set_params', {'reason': '調 CLAHE', 'kind': 'clahe', 'params': {'clip_limit': 3}}),
             ('flow.set_params', {'reason': '調模糊', 'kind': 'denoise', 'params': {'blur_kernel': 5}})]
    interrupted = '你暫停了 J.A.R.V.I.S.，這一步沒有完成'
    # (tag, turn, whether the page reported the step it was interrupted in)
    for tag, turn, reported in (('take-over', edits, True), ('not-started', edits, False),
                                ('take-over-one', edits[:1], True)):
        fake.add(tag, [turn, [('respond', {'message': '已確認畫面'})]], ids=True)
        run_id = start(project_id, f'verify-{tag}', f'#{tag}')
        first = settled(run_id, 'awaiting_client')['pending']
        agent_runs.pause(run_id)
        if reported:
            post_client(run_id, first['step_id'], ok=False, error=interrupted)
        seq = load(run_id)['seq']
        agent_runs.resume(run_id)
        run = settled(run_id, 'completed')
        resent = [event for event in agent_runs._events_after(run_id, seq) if event['type'] == 'client_command']
        assert not resent and run['model_calls'] == 2, (resent, run['model_calls'])
        assert [step['tool'] for step in run['steps']] == ['flow.set_params', 'respond'], run['steps']
        assert run['steps'][0]['status'] == 'failed' and 'ui.read_view' not in run['steps'][0]['error']
        responses = answered(tag, 1)
        unrun = len(turn) - 1 if reported else len(turn)
        expected = [interrupted] * (len(turn) - unrun) + [agent_runs.PAUSED_NOT_RUN] * unrun
        assert [response['error'] for response in responses] == expected, responses
        assert any('ui.read_view' in response.get('note', '') for response in responses), responses
    fake.add('reconnect', [[('ui.read_view', {'reason': '看畫面'})], [('respond', {'message': '畫面確認完成'})]])
    run_id = start(None, 'verify-reconnect', '#reconnect')
    pending = settled(run_id, 'awaiting_client')['pending']
    agent_runs._pause(run_id, 'client_timeout', expect=(pending['step_id'], pending['issued_at']))
    agent_runs.resume(run_id)
    run = load(run_id)
    assert run['status'] == 'awaiting_client' and run['pending']['step_id'] == pending['step_id'], run['pending']
    post_client(run_id, pending['step_id'], ok=True, summary='已讀取畫面')
    assert settled(run_id, 'completed')['final']['message'] == '畫面確認完成'
    fake.add('question', [[('ask_user', {'reason': '確認', 'question': '要繼續嗎？', 'options': ['要', '不要']})],
                          [('respond', {'message': '好的，繼續'})]])
    run_id = start(None, 'verify-question', '#question')
    question = settled(run_id, 'awaiting_user')['pending']
    agent_runs.pause(run_id)
    agent_runs.resume(run_id)
    run = load(run_id)
    assert run['status'] == 'awaiting_user' and run['pending']['step_id'] == question['step_id'], run['pending']
    agent_runs.resolve_answer(run_id, agent_runs.Answer(step_id=question['step_id'], answer='要'))
    assert settled(run_id, 'completed')['final']['message'] == '好的，繼續'
    # The handoff or job wait itself resumes, but what Gemini queued behind it
    # is answered unrun, whether you finish the handoff before or after 繼續.
    handoff_tool = registry.TOOLS['ui.handoff']

    def handoff_payload(ctx, args):
        # The runtime is under test here, not the tool's readiness checks.
        return {'kind': 'handoff', 'target': args.target, 'message': args.message, 'prefill': {},
                'page': 'any', 'anchor': args.target}

    def finish_handoff(run_id, pending):
        agent_runs.resolve_handoff(run_id, agent_runs.HandoffOutcome(step_id=pending['step_id'], outcome='done'))

    def end_wait(run_id, pending):
        with agent_runs._lock(run_id):
            run = load(run_id)
            run['pending']['deadline'] = time.time() - 1
            agent_runs._save(run)
        agent_runs._resolve_job(run_id)

    queued = service.uid()
    service.put_job({'id': queued, 'project_id': project_id, 'kind': 'inference', 'status': 'queued',
                     'method': 'patchcore', 'progress': 0, 'total': 3, 'created': time.time(), 'results': []})
    save = ('ui.handoff', {'reason': '請你保存', 'target': 'project.save', 'message': '請按儲存草稿'})
    wait_call = ('jobs.wait', {'reason': '等工作', 'timeout_s': 30,
                               'job': registry.ToolContext(service, {'project_id': project_id}).alias('job', queued)})
    registry.TOOLS['ui.handoff'] = dataclasses.replace(handoff_tool, run=handoff_payload)
    try:
        # (tag, first call, status it waits in, how it resolves, resolved while still paused)
        for tag, first, waiting, resolve, early in (
                ('handoff-after', save, 'awaiting_user', finish_handoff, False),
                ('handoff-during', save, 'awaiting_user', finish_handoff, True),
                ('job-after', wait_call, 'waiting_job', end_wait, False)):
            fake.add(tag, [[first, edits[0]], [('respond', {'message': '已確認畫面'})]], ids=True)
            run_id = start(project_id, f'verify-{tag}', f'#{tag}')
            pending = settled(run_id, waiting)['pending']
            agent_runs.pause(run_id)
            seq = load(run_id)['seq']
            if early:
                resolve(run_id, pending)
            agent_runs.resume(run_id)
            if not early:
                assert load(run_id)['status'] == waiting, load(run_id)['status']
                resolve(run_id, pending)
            run = settled(run_id, 'completed')
            resent = [event for event in agent_runs._events_after(run_id, seq) if event['type'] == 'client_command']
            assert not resent and run['model_calls'] == 2, (resent, run['model_calls'])
            assert [step['tool'] for step in run['steps']] == [first[0], 'respond'], run['steps']
            responses = answered(tag, 1)
            assert responses[0]['ok'] and responses[1]['error'] == agent_runs.PAUSED_NOT_RUN, responses
            assert any('ui.read_view' in response.get('note', '') for response in responses), responses
    finally:
        registry.TOOLS['ui.handoff'] = handoff_tool
    service.put_job({**service.get_job(queued), 'status': 'cancelled'})
    print('resume after your pause: ok')

    # A reload mid-run loses the page's unsaved draft with the run's earlier
    # edits. The first report from the reloaded page says so (reloaded, set by
    # hooks/use-agent-run.ts): the step it was running, the next step it then
    # refuses to run, a read it runs afresh, your answer or your handoff. The
    # calls queued behind it are answered unrun with reload wording (never the
    # pause text), Gemini is told, and nothing acts on the screen until it has
    # seen it again (an edit sent with the read waits for the read's result);
    # a reply written in the same turn as a refused edit waits.
    validate, read = ('flow.validate', {'reason': '檢查接線'}), ('ui.read_view', {'reason': '確認畫面'})
    claim = ('respond', {'message': '兩項修改都完成了'})
    redone = ('respond', {'message': '已確認畫面並重做修改'})
    in_flight = '畫面在執行這一步時重新整理或關閉，這一步沒有完成；請先確認目前畫面狀態'
    not_run = '畫面重新整理過，這一步沒有執行；未保存的修改可能已遺失，請先確認目前畫面狀態'

    def command(run_id, name):
        """The browser command the run waits for next, which must be `name`."""
        run = settled(run_id, 'awaiting_client', 'awaiting_user', 'waiting_job', 'paused', 'completed', 'failed')
        assert run['status'] == 'awaiting_client' and run['pending']['name'] == name, \
            (run['status'], run['pending'], run['final'])
        return run['pending']

    def told(responses, index):
        assert agent_runs.RELOADED_NOTE in responses[index].get('note', ''), responses
        assert '暫停' not in json.dumps(responses, ensure_ascii=False), responses

    fake.add('reload', [[edits[0], edits[1], validate, claim], [edits[1], claim], [read, edits[0]], edits, [redone]],
             ids=True)
    run_id = start(project_id, 'verify-reload', '#reload')
    first = settled(run_id, 'awaiting_client')['pending']
    post_client(run_id, first['step_id'], ok=True, summary='已調整 CLAHE')
    cut = wait_for(lambda: (pending := load(run_id)['pending']) and pending['step_id'] != first['step_id'] and pending)
    seq = load(run_id)['seq']
    post_client(run_id, cut['step_id'], ok=False, error=in_flight, reloaded=True)
    post_client(run_id, command(run_id, 'ui.read_view')['step_id'], ok=True, summary='已讀取畫面')
    # The edit sent with the read is not run: Gemini sees the read first.
    assert command(run_id, 'flow.set_params') and load(run_id)['model_calls'] == 4, load(run_id)['model_calls']
    for _ in edits:
        post_client(run_id, command(run_id, 'flow.set_params')['step_id'], ok=True, summary='已重做修改')
    run = settled(run_id, 'completed')
    sent = [event['data']['name'] for event in agent_runs._events_after(run_id, seq) if event['type'] == 'client_command']
    assert sent == ['ui.read_view', 'flow.set_params', 'flow.set_params'], sent
    assert ([step['tool'] for step in run['steps']]
            == ['flow.set_params'] * 2 + ['ui.read_view'] + ['flow.set_params'] * 2 + ['respond']), run['steps']
    assert run['final']['message'] == redone[1]['message'], run['final']
    responses = answered('reload', 1)
    assert [item.get('error') for item in responses] == [None, in_flight] + [agent_runs.RELOADED_NOT_RUN] * 2, responses
    told(responses, 1)
    # An edit chosen before the read is refused, and so is the reply sent with
    # it; one sent with the read waits for Gemini to see the read; then edits
    # run again.
    assert answered('reload', 2) == [{'ok': False, 'error': agent_runs.RELOADED_NOT_RUN},
                                     {'ok': False, 'error': agent_runs.RESPOND_WITHHELD}], answered('reload', 2)
    assert answered('reload', 3) == [{'ok': True, 'result': {'summary': '已讀取畫面'}},
                                     {'ok': False, 'error': agent_runs.REREAD_WITHHELD}], answered('reload', 3)
    assert all(item['ok'] for item in answered('reload', 4)) and 'reread' not in load(run_id), load(run_id)
    # Reloaded between steps: the page refuses the next edit it is given.
    fake.add('reload-next', [[edits[0]], [edits[1], validate, claim], [read], [redone]], ids=True)
    run_id = start(project_id, 'verify-reload-next', '#reload-next')
    post_client(run_id, settled(run_id, 'awaiting_client')['pending']['step_id'], ok=True, summary='已調整 CLAHE')
    post_client(run_id, command(run_id, 'flow.set_params')['step_id'], ok=False, error=not_run, reloaded=True)
    post_client(run_id, command(run_id, 'ui.read_view')['step_id'], ok=True, summary='已讀取畫面')
    assert settled(run_id, 'completed')['final']['message'] == redone[1]['message']
    responses = answered('reload-next', 2)
    assert [item['error'] for item in responses] == [not_run] + [agent_runs.RELOADED_NOT_RUN] * 2, responses
    told(responses, 0)
    # A connection pause (the reload took long) still ends with the late report.
    fake.add('reload-timeout', [edits, [read], [redone]], ids=True)
    run_id = start(project_id, 'verify-reload-timeout', '#reload-timeout')
    pending = settled(run_id, 'awaiting_client')['pending']
    agent_runs._pause(run_id, 'client_timeout', expect=(pending['step_id'], pending['issued_at']))
    assert load(run_id)['pause']['reason'] == 'client_timeout', load(run_id)['pause']
    post_client(run_id, pending['step_id'], ok=False, error=in_flight, reloaded=True)
    post_client(run_id, command(run_id, 'ui.read_view')['step_id'], ok=True, summary='已讀取畫面')
    settled(run_id, 'completed')
    responses = answered('reload-timeout', 1)
    assert [item['error'] for item in responses] == [in_flight, agent_runs.RELOADED_NOT_RUN], responses
    told(responses, 0)
    # A read the reloaded page runs (afresh) counts as reading the screen again.
    fake.add('reload-read', [[read, edits[0]], [edits[0]], [redone]], ids=True)
    run_id = start(project_id, 'verify-reload-read', '#reload-read')
    post_client(run_id, settled(run_id, 'awaiting_client')['pending']['step_id'], ok=True, summary='已讀取畫面',
                reloaded=True)
    post_client(run_id, command(run_id, 'flow.set_params')['step_id'], ok=True, summary='已調整 CLAHE')
    run = settled(run_id, 'completed')
    responses = answered('reload-read', 1)
    assert responses[0]['ok'] and responses[1]['error'] == agent_runs.RELOADED_NOT_RUN, responses
    told(responses, 0)
    assert [step['tool'] for step in run['steps']] == ['ui.read_view', 'flow.set_params', 'respond'], run['steps']
    ask = ('ask_user', {'reason': '確認', 'question': '要保存嗎？', 'options': ['要', '不要']})
    registry.TOOLS['ui.handoff'] = dataclasses.replace(handoff_tool, run=handoff_payload)
    try:
        for tag, first, resolve in (
                ('reload-handoff', save, lambda run_id, step_id: agent_runs.resolve_handoff(
                    run_id, agent_runs.HandoffOutcome(step_id=step_id, outcome='done', reloaded=True))),
                ('reload-answer', ask, lambda run_id, step_id: agent_runs.resolve_answer(
                    run_id, agent_runs.Answer(step_id=step_id, answer='要', reloaded=True)))):
            fake.add(tag, [[first, edits[0]], [save], [read], [redone]], ids=True)
            run_id = start(project_id, f'verify-{tag}', f'#{tag}')
            resolve(run_id, settled(run_id, 'awaiting_user')['pending']['step_id'])
            post_client(run_id, command(run_id, 'ui.read_view')['step_id'], ok=True, summary='已讀取畫面')
            run = settled(run_id, 'completed')
            responses = answered(tag, 1)
            assert responses[0]['ok'] and responses[1]['error'] == agent_runs.RELOADED_NOT_RUN, responses
            told(responses, 0)
            # A handoff chosen before the read is refused as well.
            assert answered(tag, 2) == [{'ok': False, 'error': agent_runs.RELOADED_NOT_RUN}], answered(tag, 2)
            assert [step['tool'] for step in run['steps']] == [first[0], 'ui.read_view', 'respond'], run['steps']
    finally:
        registry.TOOLS['ui.handoff'] = handoff_tool
    print('reload mid-run: ok')

    # A crashing tool fails its step, is logged, and the run continues.
    logger = logging.getLogger('backend.agent_runs')
    records, original = Records(), registry.TOOLS['context.projects']

    def crash(ctx, args):
        raise TypeError('NoneType is not subscriptable')

    registry.TOOLS['context.projects'] = dataclasses.replace(original, run=crash)
    logger.addHandler(records)
    logger.propagate = False
    try:
        fake.add('crash', [[('context.projects', {'reason': '列專案'})], [('respond', {'message': '改用其他做法'})]])
        run = settled(start(None, 'verify-crash', '#crash'), 'completed', 'failed')
    finally:
        registry.TOOLS['context.projects'] = original
        logger.removeHandler(records)
        logger.propagate = True
    assert run['status'] == 'completed' and run['steps'][0]['status'] == 'failed', run['steps']
    assert any(record.exc_info for record in records.records), 'the crash was not logged'
    print('tool crash: ok')

    # Calls queued behind a failed step of the same turn assumed it worked: a
    # handoff (or edit) there is answered unrun, reads still run.
    def fails(ctx, args):
        raise registry.ToolError('這個區域無法設定', hint='先切換到訓練流程')

    registry.TOOLS['context.projects'] = dataclasses.replace(original, run=fails)
    try:
        fake.add('failed-batch', [
            [('context.projects', {'reason': '設定區域'}),
             ('ui.handoff', {'reason': '請你建立', 'target': 'project.create', 'message': '區域已設定，請建立專案'}),
             ('context.label_datasets', {'reason': '確認資料集'})],
            [('respond', {'message': '區域沒有設定成功，改用其他做法'})]])
        run = settled(start(None, 'verify-failed-batch', '#failed-batch'), 'completed', 'failed', 'awaiting_user')
    finally:
        registry.TOOLS['context.projects'] = original
    assert run['status'] == 'completed', (run['status'], run.get('pending'))
    assert [step['tool'] for step in run['steps']] == ['context.projects', 'context.label_datasets', 'respond']
    responses = answered('failed-batch', 1)
    assert responses[1] == {'ok': False, 'error': agent_runs.FAILED_NOT_RUN}, responses[1]
    assert responses[2]['ok'] is True, responses[2]
    print('calls after a failed step: ok')

    # Readable timeline text; refs and hints reach only the model.
    image_id = service.uid()
    with service.db() as connection:
        connection.execute('INSERT INTO images VALUES(?,?,?,?,?,?,?,0)',
                           (image_id, project_id, 'scratch_001.png', 'sha', 64, 64, '{}'))
    ctx = registry.ToolContext(service, {'project_id': project_id})
    image_ref = ctx.alias('image', image_id)
    assert registry.humanize(f'查看 {image_ref} 的疊圖', ctx) == '查看「scratch_001.png」的疊圖'
    assert registry.humanize('建立應用流程「計數 v1」，找不到 v99', ctx) == '建立應用流程「計數 v1」，找不到 v99'
    assert ctx.display('image', image_ref) == 'scratch_001.png' and ctx.display('version', 'v99') == 'v99'
    second_image = service.uid()
    with service.db() as connection:
        connection.execute('INSERT INTO images VALUES(?,?,?,?,?,?,?,0)',
                           (second_image, project_id, 'scratch_002.png', 'sha2', 64, 64, '{}'))
    fresh = registry.ToolContext(service, {'project_id': project_id})
    assert fresh.alias('image', image_id) == image_ref, 'refs must never be renumbered'
    assert fresh.alias('image', second_image) == f'img{int(image_ref[3:]) + 1}'
    originals = {name: registry.TOOLS[name] for name in ('context.projects', 'context.label_datasets')}

    def refuse(ctx, args):
        raise registry.ToolError('這張圖片還沒有結果', hint=f'先對 {image_ref} 執行 inference.run')

    def ready(ctx, args):
        return registry.ToolResult(summary=f'{image_ref} 已就緒', data={'image': image_ref}, hint='模型專用提示')

    registry.TOOLS['context.projects'] = dataclasses.replace(
        originals['context.projects'], run=refuse,
        describe=lambda args, ctx: f'檢查「{ctx.display("image", image_ref)}」')
    registry.TOOLS['context.label_datasets'] = dataclasses.replace(
        originals['context.label_datasets'], run=ready, describe=lambda args: f'查看 {image_ref}')
    try:
        fake.add('display', [[('context.projects', {'reason': f'看 {image_ref}'}),
                              ('context.label_datasets', {'reason': '確認'})], [('respond', {'message': '完成'})]])
        run = settled(start(project_id, 'verify-display', '#display'), 'completed', 'failed')
    finally:
        registry.TOOLS.update(originals)
    refused, shown = run['steps'][0], run['steps'][1]
    assert refused['describe'] == '檢查「scratch_001.png」' and refused['reason'] == '看「scratch_001.png」', refused
    assert refused['error'] == '這張圖片還沒有結果', refused
    assert shown['describe'] == '查看「scratch_001.png」' and shown['summary'] == '「scratch_001.png」已就緒', shown
    assert reply('display', 1)['hint'] == f'先對 {image_ref} 執行 inference.run', reply('display', 1)
    assert reply('display', 1, 1) == {'ok': True, 'result': {'image': image_ref}, 'hint': '模型專用提示'}
    # A name written over its own ref, or right next to it, is shown once.
    version_id = service.uid()
    with service.db() as connection:
        connection.execute('INSERT INTO versions VALUES(?,?,?)',
                           (version_id, project_id, json.dumps({'id': version_id, 'name': 'x', 'created': time.time()})))
    version_ref = registry.ToolContext(service, {'project_id': project_id}).alias('version', version_id)
    with service.db() as connection:
        connection.execute('UPDATE versions SET body=? WHERE id=?', (json.dumps(
            {'id': version_id, 'name': f'transistor {version_ref}', 'created': time.time()}), version_id))
    ctx = registry.ToolContext(service, {'project_id': project_id})
    assert registry.humanize(f'用 transistor {version_ref} 檢測', ctx) == f'用 transistor {version_ref} 檢測'
    assert registry.humanize(f'用 {version_ref} 檢測', ctx) == f'用「transistor {version_ref}」檢測'
    assert registry.humanize(f'圖片 {image_ref}「scratch_001.png」已就緒', ctx) == '圖片「scratch_001.png」已就緒'
    # Tool names and node kinds never reach the timeline; instructions for Gemini stay in its error.
    assert registry.humanize('執行影片測試 realtime.test_video', ctx) == '執行影片測試'
    assert registry.humanize('訓練資料集 (train_input)：匯入良品', ctx) == '訓練資料集：匯入良品'
    assert registry.humanize('目前流程為 train_input→crop→preprocess', ctx) == '目前流程為訓練資料集→ROI 裁切→模型前處理'
    assert registry.readable_error('流程已有「ROI 裁切」；要調整請用 flow.set_params。') == '流程已有「ROI 裁切」。'
    assert registry.readable_error('有未儲存的變更；請先交棒「儲存草稿」（project.save）。') == '有未儲存的變更。'
    print('readable timeline and model-only hints: ok')

    # Browser facts: label images and custom nodes become refs, generator tokens are metered.
    dataset_id, label_image = service.uid(), service.uid()
    with labeling.connect(service) as connection:
        connection.execute('INSERT INTO label_datasets VALUES(?,?)',
                           (dataset_id, json.dumps({'id': dataset_id, 'name': '刮傷標註', 'created': time.time()})))
        connection.execute('INSERT INTO label_images(id,dataset_id,name,width,height,boxes) VALUES(?,?,?,?,?,?)',
                           (label_image, dataset_id, 'part.png', 32, 32, '[]'))
        connection.execute('INSERT INTO custom_node_versions VALUES(?,?,?)',
                           ('verify_node', 1, json.dumps({'id': 'verify_node', 'version': 1, 'name': '計數節點'})))
    fake.add('facts', [[('ui.read_view', {'reason': '看畫面'})], [('respond', {'message': '看完了'})]])
    run_id = start(None, 'verify-facts', '#facts')
    pending = settled(run_id, 'awaiting_client')['pending']
    usage = {'prompt': 1000, 'cached': 200, 'output': 300, 'thoughts': 100}
    post_client(run_id, pending['step_id'], ok=True, summary='已讀取畫面',
                data={'label': {'image_id': label_image}, 'definition_id': 'verify_node', '_usage': usage})
    run = settled(run_id, 'completed')
    facts = reply('facts', 1)['result']
    assert facts['label']['image_id'].startswith('li') and facts['definition_id'].startswith('cn'), facts
    assert run['usage']['effective'] == 110 * run['model_calls'] + 1200, run['usage']
    print('browser facts and generator usage: ok')

    # A run stays bound to its project: another project's handoff is not adopted, project.open is.
    project_ref = registry.ToolContext(service, {'project_id': project_id}).alias('project', other)
    registry.TOOLS['ui.handoff'] = dataclasses.replace(handoff_tool, run=handoff_payload)
    try:
        fake.add('switch', [
            [('ui.handoff', {'reason': '請你保存', 'target': 'project.save', 'message': '請按儲存草稿'})],
            [('project.open', {'reason': '切換專案', 'project': project_ref})],
            [('respond', {'message': '已切換'})],
        ])
        run_id = start(project_id, 'verify-switch', '#switch')
        run = settled(run_id, 'awaiting_user')
        assert run['pending']['project_id'] == project_id, run['pending']
        agent_runs.resolve_handoff(run_id, agent_runs.HandoffOutcome(
            step_id=run['pending']['step_id'], outcome='done', data={'project_id': other}))
        run = settled(run_id, 'awaiting_client')
        assert run['project_id'] == project_id and run['pending']['project_id'] == project_id, run['pending']
        describe = run['steps'][-1]['describe']
        assert '「另一個專案」' in describe and project_ref not in describe, describe
        handoff = reply('switch', 1)
        assert handoff['result'] == {'outcome': 'other_project', 'action': '儲存草稿'} and 'note' in handoff, handoff
        post_client(run_id, run['pending']['step_id'], ok=True, summary='已開啟專案')
        run = settled(run_id, 'completed')
        opened = reply('switch', 2)
        assert run['project_id'] == other and '已切換專案' in opened['note'] and opened['result']['digest'], opened
        fake.add('create', [[('ui.handoff', {'reason': '建專案', 'target': 'project.create', 'message': '請建立專案'})],
                            [('respond', {'message': '專案已建立'})]])
        run_id = start(None, 'verify-create', '#create')
        agent_runs.resolve_handoff(run_id, agent_runs.HandoffOutcome(
            step_id=settled(run_id, 'awaiting_user')['pending']['step_id'], outcome='done',
            data={'project_id': other}))
        run = settled(run_id, 'completed')
    finally:
        registry.TOOLS['ui.handoff'] = handoff_tool
    created = reply('create', 1)['result']
    assert run['project_id'] == other and created['outcome'] == 'done' and created['digest'], created
    print('run project binding: ok')

    # Waiting: a timed-out wait says so; stopping a run stops the work it started.
    job_id = service.uid()
    service.put_job({'id': job_id, 'project_id': project_id, 'kind': 'inference', 'status': 'queued',
                     'method': 'patchcore', 'progress': 0, 'total': 3, 'created': time.time(), 'results': []})
    job_ref = registry.ToolContext(service, {'project_id': project_id}).alias('job', job_id)
    fake.add('wait', [[('jobs.wait', {'reason': '等工作', 'job': job_ref, 'timeout_s': 30})],
                      [('respond', {'message': '工作還在跑'})]])
    run_id = start(project_id, 'verify-wait', '#wait')
    run = settled(run_id, 'waiting_job')
    assert run['pending']['name'].startswith('圖片檢測'), run['pending']
    with agent_runs._lock(run_id):
        run = load(run_id)
        run['pending']['deadline'] = time.time() - 1
        agent_runs._save(run)
    agent_runs._resolve_job(run_id)
    settled(run_id, 'completed')
    waited = reply('wait', 1)['result']
    assert waited['status'] == 'still_running' and waited['job_status'] == 'queued', waited
    fake.add('stop-work', [[('ask_user', {'reason': '確認', 'question': '要繼續嗎？', 'options': ['要', '不要']})]])
    run_id = start(project_id, 'verify-stop-work', '#stop-work')
    settled(run_id, 'awaiting_user')
    with agent_runs._lock(run_id):
        run = load(run_id)
        run['work'] = [{'kind': 'job', 'id': job_id}]
        agent_runs._save(run)
    assert agent_runs.cancel(run_id)['status'] == 'cancelled'
    job = service.get_job(job_id)
    assert job.get('cancel_requested') is True, job
    service.put_job({**job, 'status': 'cancelled'})
    print('job waits and stopping started work: ok')

    # Handoff results name the action as the callout shows it, and saves report
    # what was stored (your threshold, confidence and version name, not the
    # values Gemini suggested or prefilled).
    from backend import lifecycle
    from backend.agent_tools import prompt, ui

    fake.add('action', [[('ui.handoff', {'reason': '請你保存', 'target': 'project.save', 'message': '保存剛才的修改'})],
                        [('respond', {'message': '你略過了保存'})]], ids=True)
    run_id = start(project_id, 'verify-action', '#action')
    agent_runs.resolve_handoff(run_id, agent_runs.HandoffOutcome(
        step_id=settled(run_id, 'awaiting_user')['pending']['step_id'], outcome='skipped'))
    settled(run_id, 'completed')
    assert answered('action', 1) == [{'ok': True, 'result': {'outcome': 'skipped', 'action': '儲存草稿'}}], \
        answered('action', 1)
    calibrations, project = {}, service.load_project(project_id)
    for method, rules in (('patchcore', lifecycle.Rules(threshold=2.9, pixel_threshold=1.5, min_area=40)),
                          ('classifier', lifecycle.Rules(confidence=.6, normal_classes=['OK']))):
        calibrations[method] = service.uid()
        service.put_job({'id': calibrations[method], 'project_id': project_id, 'kind': 'calibration',
                         'split': 'calibration', 'status': 'completed', 'method': method, 'created': time.time(),
                         'results': []})
        project.calibrations[method] = {'job_id': calibrations[method], 'method': method, 'sources': [],
                                        'rules': rules.model_dump()}
    service.store_project(project_id, project)
    version_id = service.uid()
    lifecycle.save_record('versions', project_id, {'id': version_id, 'name': '刮傷檢測 v2', 'method': 'patchcore',
                                                   'created': time.time()})
    ready = ui._preconditions
    # The saved records are under test here, not whether the buttons are ready.
    ui._preconditions = lambda ctx, target: None
    try:
        fake.add('saved', [
            [('ui.handoff', {'reason': '請你調門檻', 'target': 'calibration.adjust', 'message': '建議門檻 3.5'})],
            [('ui.handoff', {'reason': '請你保存', 'target': 'calibration.save', 'message': '建議最低信心 0.5'})],
            [('ui.handoff', {'reason': '請你發布', 'target': 'version.publish', 'message': '發布新版本',
                             'prefill': {'name': '刮傷檢測 v1'}})],
            [('respond', {'message': '門檻與版本已保存'})]], ids=True)
        run_id = start(project_id, 'verify-saved', '#saved')
        for target, data in (('calibration.adjust', {'job_id': calibrations['patchcore']}),
                             ('calibration.save', {'job_id': calibrations['classifier']}),
                             ('version.publish', {'version_id': version_id})):
            pending = wait_for(lambda: (run := load(run_id))['status'] == 'awaiting_user'
                               and run['pending']['target'] == target and run['pending'])
            agent_runs.resolve_handoff(run_id, agent_runs.HandoffOutcome(
                step_id=pending['step_id'], outcome='done', data=data))
        settled(run_id, 'completed')
    finally:
        ui._preconditions = ready
    adjusted, saved, published = (answered('saved', call)[0]['result'] for call in (1, 2, 3))
    alias = registry.ToolContext(service, {'project_id': project_id}).alias
    assert adjusted == {'outcome': 'done', 'action': '調整判定門檻', 'job_id': alias('job', calibrations['patchcore']),
                        'rules': {'threshold': 2.9, 'pixel_threshold': 1.5, 'min_area': 40}}, adjusted
    assert saved == {'outcome': 'done', 'action': '保存校準設定', 'job_id': alias('job', calibrations['classifier']),
                     'rules': {'confidence': .6, 'normal_classes': ['OK']}}, saved
    assert published == {'outcome': 'done', 'action': '發布檢測版本', 'version_id': alias('version', version_id),
                         'name': '刮傷檢測 v2'}, published
    # What Gemini reads: the callout already names the action (the browser's
    # HANDOFF_TARGETS labels, which are not always the button's text), and
    # replies take that name, the saved rules and version name from the result.
    declared = next(item for item in registry.declarations() if item['name'] == 'ui.handoff')
    message = declared['parametersJsonSchema']['properties']['message']['description']
    rule = [line for line in prompt.system_prompt().splitlines() if 'action' in line]
    assert '操作名稱' in message and rule and 'rules' in rule[0] and 'name' in rule[0], (message, rule)
    assert '按鈕名稱' not in message + prompt.system_prompt(), message
    print('handoff results: ok')

    # Where to look, where to count and what passes are yours: the tools refuse
    # to fill them in and point at the handoffs that let you set them.
    from backend.agent_tools import pipeline
    for kind, params in (('detection_roi', {'roi_box': '0,0,1,1'}), ('custom_logic', {'min_ratio': 1.3}),
                         ('detector', {'confidence': .5}), (None, {'line': {'x1': .5}})):
        try:
            pipeline.check_params(kind, params)
        except registry.ToolError as error:
            assert 'pipeline.configure' in (error.hint or ''), error.hint
        else:
            raise AssertionError(f'{kind} {params} must be left to you')
    assert pipeline.check_params('tracker', {'max_missed': 10}) == {'max_missed': 10}
    assert pipeline.check_params('custom_logic', {'line_id': 'line-b'}) == {'line_id': 'line-b'}
    assert 'flow.set_region' not in registry.TOOLS
    assert {'flow.region', 'pipeline.configure'} <= set(ui.HANDOFF_TARGETS)
    print('settings left to you: ok')


def live(http, project_id):
    load_key()
    if not os.environ.get('GEMINI_API_KEY'):
        raise SystemExit('需要 GEMINI_API_KEY 才能執行 --live 驗證')
    total = 0
    for title, message, conversation in (
        ('狀態問答', '目前專案進度如何？', 'verify-live-status'),
        ('建立流程', '幫我建立金屬零件刮傷的 PatchCore 外觀檢測流程，加入 CLAHE 增強局部對比', 'verify-live-build'),
        ('追問', '把 coreset 比例改成 0.05', 'verify-live-build'),
    ):
        print(f'== {title}')
        snapshot = drive(http, project_id, conversation, message)
        usage = snapshot['usage']
        total += usage['effective']
        print(f'  => {snapshot["status"]} · {usage["calls"]} 次呼叫 · 有效 {usage["effective"]} tokens'
              f'（輸入 {usage["prompt"]}，快取 {usage["cached"]}）')
        assert snapshot['status'] == 'completed', snapshot['error']
    print(f'live runs ok: {total} effective tokens in total')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='使用真實 Gemini（會產生 API 費用）')
    args = parser.parse_args()
    if (sys.stdout.encoding or '').lower().replace('-', '') != 'utf8':
        # Consoles such as cp950 cannot print every timeline character.
        sys.stdout.reconfigure(errors='replace')
    os.environ['INSPECTFLOW_DATA'] = tempfile.mkdtemp(prefix='inspectflow-agent-runs-')
    if not args.live:
        os.environ.setdefault('GEMINI_API_KEY', 'scripted-test-key')
    else:
        load_key()
    from fastapi.testclient import TestClient
    from backend import main as service

    http = TestClient(service.app)
    project = http.post('/api/projects', json={'name': '刮傷檢測驗證'}).json()
    if args.live:
        live(http, project['id'])
    else:
        scripted(http, project['id'])
        protocol(http, project['id'])


if __name__ == '__main__':
    main()
    # The run watcher is a daemon thread; exit without waiting for it.
    sys.stdout.flush()
    os._exit(0)
