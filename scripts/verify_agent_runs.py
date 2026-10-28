"""Verify multi-step Agent runs on a cold, temporary data directory.

Default mode replaces Gemini with a scripted model and checks the run
protocol end to end: plan, server and browser steps, a failed step followed by
a correction, a handoff, the final reply and the Gemini function-response
rules (one response per call, same ids and order). It then checks run control
in-process: replies held back until results are read, hard call/step limits,
queued pause/cancel, connection timeouts, tool crashes, the project a run is
bound to, readable timeline text and what reaches the model.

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

    def add(self, tag, turns, gate=None):
        self.scenarios[tag] = {'turns': list(turns), 'gate': gate, 'seen': [], 'entered': threading.Event()}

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
        parts = [{'functionCall': {'name': name, 'args': args}} for name, args in calls]
        return agent_gemini.GeminiTurn(content={'role': 'model', 'parts': parts},
                                       calls=[{'id': None, 'name': name, 'args': args} for name, args in calls],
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
    fake.add('slow', [[('respond', {'message': '慢的完成'})]], gate=gate)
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
    handoff_tool = registry.TOOLS['ui.handoff']

    def handoff_payload(ctx, args):
        # The runtime is under test here, not the tool's readiness checks.
        return {'kind': 'handoff', 'target': args.target, 'message': args.message, 'prefill': {},
                'page': 'any', 'anchor': args.target}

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
        assert handoff['result'] == {'outcome': 'other_project'} and 'note' in handoff, handoff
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
