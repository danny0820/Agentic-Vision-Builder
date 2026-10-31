"""Durable multi-step Agent runs.

Gemini decides the next registry tool calls; this module validates and
executes them. Server tools run here, client tools are sent to the browser
command bus, and pause tools (questions, handoffs, job waits) suspend the run
until the user or the job resolves them. Every state change is appended to an
event log that the browser reads with long polling.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import math
import os
import re
import threading
import time
from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from . import agent_gemini, agent_provider
from .agent_tools import registry
from .agent_tools.registry import ToolContext, ToolError, ToolResult


log = logging.getLogger(__name__)
TERMINAL = {'completed', 'failed', 'cancelled', 'interrupted'}
ACTIVE = {'running', 'awaiting_client', 'awaiting_user', 'waiting_job', 'paused'}
MAX_MODEL_CALLS = max(2, int(os.getenv('INSPECTFLOW_AGENT_MAX_CALLS', '14')))
MAX_STEPS = 40
# Calls of one model turn that are executed; the rest are answered unrun.
MAX_BATCH_CALLS = 12
# Model calls allowed once only `respond` is left before the run is closed.
MAX_FINAL_ATTEMPTS = 2
TOKEN_BUDGET = max(5000, int(os.getenv('INSPECTFLOW_AGENT_TOKEN_BUDGET', '60000')))
CLIENT_TIMEOUT = 45
MAX_PAYLOAD_CHARS = 20000
CONVERSATION = re.compile(r'^[A-Za-z0-9_-]{8,80}$')
USAGE_KEYS = ('prompt', 'cached', 'output', 'thoughts')
# Read-only tools whose results the model needs before it may reply.
UNSEEN_EXEMPT = {'plan.set', 'ui.focus'}
RESPOND_WITHHELD = ('這則回覆寫在同一回合前面步驟的結果出來之前（失敗、使用者的回答、交棒結果、工作結果或讀取到的資料），'
                    '所以沒有送出；請根據這些結果再用 respond 回覆。')
# Answer to the calls Gemini chose before you paused or took over: after 繼續
# they are not run, because you may have changed the screen meanwhile.
PAUSED_NOT_RUN = '你暫停過 J.A.R.V.I.S.，這一步沒有執行；畫面可能已被你修改，請先用 ui.read_view 確認目前狀態再繼續'
# The same after the page reloaded during the run: its unsaved draft, with the
# edits of this run's earlier steps, is gone. Also the answer to screen
# changes Gemini chooses before it has read the screen again.
RELOADED_NOT_RUN = ('畫面重新整理過，這一步沒有執行；未保存的草稿（包括這次任務先前的修改）可能已遺失，'
                    '請先用 ui.read_view 確認目前狀態再繼續')
RELOADED_NOTE = ('畫面在這次任務中重新整理過，未保存的草稿（包括這次任務先前步驟的修改）可能已遺失；'
                 '先用 ui.read_view 確認目前狀態，需要時重做，不可說遺失的修改已完成。')
# Screen changes sent in the same turn as that re-read wait for its result.
REREAD_WITHHELD = '畫面重新整理過，這一步寫在 ui.read_view 的結果出來之前，所以沒有執行；請根據讀取到的畫面再決定是否重做'
# Answer to the calls Gemini queued behind a step of the same turn that failed:
# they assumed it worked (a handoff saying it was done, edits on the wrong flow).
FAILED_NOT_RUN = '同一回合前面的步驟失敗了，這一步沒有執行；請先根據失敗的結果修正，再決定是否重做這一步'
SWITCHED = '已切換專案：先前的 img/v/a/j/s/p/vid 參照都已失效，'

api = None
router = None
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix='agent-run')
_locks: dict[str, threading.Lock] = {}
# Guards _locks, _control and _rerun.
_locks_guard = threading.Lock()
# Pause/cancel requested while the run lock was busy; cancel outranks pause.
_control: dict[str, str] = {}
# Runs whose advance was requested while another thread held the run lock.
_rerun: set[str] = set()
_watcher_started = False


class RunRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def validated(request):
            try:
                return await handler(request)
            except RequestValidationError:
                raise HTTPException(422, '請求格式不正確，請重新整理頁面後再試') from None

        return validated


class RunView(BaseModel):
    """What the browser shows when the run starts; facts only, never commands."""
    model_config = ConfigDict(extra='ignore')
    page: Literal['agent', 'label', 'flow', 'realtime'] = 'agent'
    flow_editor: Literal['models', 'application'] | None = None
    method: str | None = Field(default=None, max_length=40)
    mode: Literal['train', 'inference'] | None = None
    dirty: bool = False
    selected_node: str | None = Field(default=None, max_length=80)
    flow_chain: list[str] = Field(default_factory=list, max_length=40)
    pipeline: dict[str, Any] | None = None
    label: dict[str, Any] | None = None
    realtime: dict[str, Any] | None = None
    results_open: bool = False


class ClientResult(BaseModel):
    model_config = ConfigDict(extra='forbid')
    step_id: str = Field(min_length=1, max_length=40)
    ok: bool
    summary: str = Field(default='', max_length=300)
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = Field(default=None, max_length=400)
    # The tab reloaded since it ran this run's earlier steps (see _reloaded).
    reloaded: bool = False


class Answer(BaseModel):
    model_config = ConfigDict(extra='forbid')
    step_id: str = Field(min_length=1, max_length=40)
    answer: str = Field(min_length=1, max_length=600)
    reloaded: bool = False


class HandoffOutcome(BaseModel):
    model_config = ConfigDict(extra='forbid')
    step_id: str = Field(min_length=1, max_length=40)
    outcome: Literal['done', 'skipped']
    data: dict[str, Any] = Field(default_factory=dict)
    reloaded: bool = False


# ---------------------------------------------------------------------------
# Persistence

def _lock(run_id: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(run_id, threading.Lock())


def _release(run_id: str, lock: threading.Lock):
    """Release the run lock and run an advance that was requested meanwhile."""
    lock.release()
    with _locks_guard:
        again = run_id in _rerun
        _rerun.discard(run_id)
    if again:
        schedule(run_id)


def _queue_control(run_id: str, action: str):
    with _locks_guard:
        if action == 'cancel' or _control.get(run_id) != 'cancel':
            _control[run_id] = action


def _take_control(run_id: str, only: str | None = None) -> str | None:
    with _locks_guard:
        if only is not None and _control.get(run_id) != only:
            return None
        return _control.pop(run_id, None)


def _load(run_id: str) -> tuple[dict, list]:
    with api.db() as connection:
        row = connection.execute('SELECT body,history FROM agent_runs WHERE id=?', (run_id,)).fetchone()
    if row is None:
        raise HTTPException(404, '找不到這次 J.A.R.V.I.S. 任務')
    return json.loads(row['body']), json.loads(row['history'])


def _emit(run: dict, kind: str, data: dict):
    run['seq'] = run.get('seq', 0) + 1
    run.setdefault('_events', []).append({'seq': run['seq'], 'at': time.time(), 'type': kind, 'data': data})


def _save(run: dict, history: list | None = None, *, insert=False):
    run['updated_at'] = time.time()
    events = run.pop('_events', [])
    body = json.dumps(run, ensure_ascii=False, allow_nan=False)
    with api.db() as connection:
        if insert:
            connection.execute('INSERT INTO agent_runs VALUES(?,?,?,?,?,?)',
                               (run['id'], run.get('project_id'), run['conversation_id'], run['status'], body,
                                json.dumps(history or [], ensure_ascii=False)))
        elif history is None:
            connection.execute('UPDATE agent_runs SET status=?,body=? WHERE id=?', (run['status'], body, run['id']))
        else:
            connection.execute('UPDATE agent_runs SET status=?,body=?,history=? WHERE id=?',
                               (run['status'], body, json.dumps(history, ensure_ascii=False), run['id']))
        connection.executemany('INSERT INTO agent_run_events VALUES(?,?,?)',
                               [(run['id'], event['seq'], json.dumps(event, ensure_ascii=False)) for event in events])


def _status(run_id: str) -> tuple[str, int]:
    with api.db() as connection:
        row = connection.execute('SELECT status FROM agent_runs WHERE id=?', (run_id,)).fetchone()
        if row is None:
            raise HTTPException(404, '找不到這次 J.A.R.V.I.S. 任務')
        seq = connection.execute('SELECT MAX(seq) AS seq FROM agent_run_events WHERE run_id=?', (run_id,)).fetchone()
    return row['status'], int(seq['seq'] or 0)


def _events_after(run_id: str, after: int) -> list[dict]:
    with api.db() as connection:
        rows = connection.execute('SELECT body FROM agent_run_events WHERE run_id=? AND seq>? ORDER BY seq LIMIT 400',
                                  (run_id, after)).fetchall()
    return [json.loads(row['body']) for row in rows]


def _public_pending(pending: dict | None) -> dict | None:
    if not pending:
        return None
    hidden = {'call_index', 'id', 'deadline', 'issued_at', 'last'}
    return {key: value for key, value in pending.items() if key not in hidden}


def snapshot(run: dict) -> dict:
    hidden = {'batch', 'notes', '_events', 'work', 'view', 'final_attempts', 'budget_noted', 'reread'}
    public = {key: value for key, value in run.items() if key not in hidden}
    public['pending'] = _public_pending(run.get('pending'))
    # A pause/cancel waiting for the current Gemini call or tool to return.
    public['control_pending'] = _control.get(run['id']) if run.get('status') in ACTIVE else None
    return public


# ---------------------------------------------------------------------------
# Steps and function responses

def _set_status(run: dict, status: str):
    if run['status'] != status:
        run['status'] = status
        _emit(run, 'status', {'status': status, 'pause': run.get('pause'), 'error': run.get('error')})


def _new_step(run: dict, call: dict, item) -> dict:
    step = {'id': f's{len(run["steps"]) + 1}', 'call': max(run.get('model_calls', 1) - 1, 0),
            'call_id': call.get('id'), 'tool': call['name'],
            'title': item.title if item else call['name'], 'domain': item.domain if item else 'meta',
            'risk': item.risk if item else 'R0', 'executor': item.executor if item else 'server',
            'describe': item.title if item else call['name'], 'reason': '', 'todo': None,
            'status': 'running', 'summary': '', 'error': None, 'recovery': False,
            'started_at': time.time(), 'ended_at': None, 'anchor': None, 'ui': None}
    run['steps'].append(step)
    return step


def _publish_step(run: dict, step: dict):
    _emit(run, 'step', dict(step))


def _finish_step(run: dict, step: dict, ok: bool, summary: str = '', error: str | None = None, ui=None):
    previous = [item for item in run['steps'] if item['id'] != step['id'] and item['status'] in ('done', 'failed')]
    step.update(status='done' if ok else 'failed', summary=(summary or '')[:300], error=None if ok else (error or summary or '失敗')[:400],
                ended_at=time.time())
    if ui is not None:
        step['ui'] = ui
    if ok and previous and previous[-1]['status'] == 'failed':
        step['recovery'] = True
    _publish_step(run, step)


def _advance_todos(run: dict, todo: int | None):
    todos = run.get('todos') or []
    if todo is None or todo >= len(todos):
        return
    changed = False
    for index, item in enumerate(todos):
        status = 'done' if index < todo and item['status'] != 'done' else 'active' if index == todo else item['status']
        if index < todo and item['status'] == 'pending':
            status = 'done'
        if status != item['status']:
            item['status'] = status
            changed = True
    if changed:
        _emit(run, 'todos', {'todos': todos})


def _response(call: dict, *, ok: bool, data: dict | None = None, summary: str = '', error: str | None = None,
              image: dict | None = None, run: dict | None = None, hint: str = '') -> dict:
    payload: dict[str, Any] = {'ok': ok}
    if ok:
        if data:
            payload['result'] = data
        elif summary:
            payload['result'] = {'summary': summary}
    else:
        payload['error'] = error or summary or '失敗'
    if hint:
        # Model-only guidance (tool names, refs) kept out of the timeline text.
        payload['hint'] = hint[:400]
    if run is not None and run.get('notes'):
        payload['note'] = '；'.join(run.pop('notes'))[:400]
    part: dict[str, Any] = {'name': call['name'], 'response': payload}
    if call.get('id'):
        part['id'] = call['id']
    if image:
        name = image.get('name') or 'image.jpg'
        payload['image'] = {'$ref': name}
        part['parts'] = [{'inlineData': {'mimeType': image['mime_type'], 'data': image['data'], 'displayName': name}}]
    return {'functionResponse': part}


def _resolve_batch_call(run: dict, response: dict):
    batch = run['batch']
    batch['responses'].append(response)
    batch['index'] += 1


ID_KINDS = {'job_id': 'job', 'session_id': 'session', 'pipeline_id': 'pipeline', 'version_id': 'version',
            'artifact_id': 'artifact', 'video_id': 'video', 'project_id': 'project', 'dataset_id': 'dataset'}


def _alias_ids(ctx: ToolContext, value, label_scope: bool, depth: int = 0):
    """Replace known raw ids in browser data with refs (img3, j2, li5, cn2 ...)."""
    if depth > 3:
        return value
    if isinstance(value, list):
        return [_alias_ids(ctx, item, label_scope, depth + 1) for item in value[:200]]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        kind = ID_KINDS.get(key)
        if key in ('image_id', 'next_image_id'):
            kind = 'label_image' if label_scope else 'image'
        if key == 'image_ids' and isinstance(item, list) and not label_scope:
            result[key] = [_safe_alias(ctx, 'image', entry) for entry in item[:200]]
            continue
        if key == 'definition_id' and isinstance(item, str):
            result[key] = _custom_alias(ctx, item)
        elif kind and isinstance(item, str):
            result[key] = _safe_alias(ctx, kind, item)
        else:
            # The label workbench reports annotation images in every view.
            result[key] = _alias_ids(ctx, item, label_scope or (key == 'label' and isinstance(item, dict)),
                                     depth + 1)
    return result


def _custom_alias(ctx: ToolContext, identifier: str) -> str:
    """Custom node id as pipeline.catalog names it (cn# or the bundled id)."""
    from .agent_tools.pipeline import custom_aliases

    try:
        return custom_aliases(ctx.api).get(identifier, identifier)
    except Exception:  # Optional table or a renamed helper: keep the raw id.
        return identifier


def _safe_alias(ctx: ToolContext, kind: str, identifier):
    if not isinstance(identifier, str):
        return identifier
    try:
        return ctx.alias(kind, identifier) or identifier
    except Exception:  # No project yet or unknown id: keep the value as is.
        return identifier


def _model_data(data: dict) -> tuple[dict, dict]:
    ui = {key[1:]: value for key, value in data.items() if key.startswith('_')}
    return {key: value for key, value in data.items() if not key.startswith('_')}, ui


# ---------------------------------------------------------------------------
# Execution

def _execute_call(run: dict, call: dict) -> str:
    """Run one call of the current batch; return 'continue' or 'suspend'."""
    item = registry.TOOLS.get(call['name'])
    step = _new_step(run, call, item)
    ctx = ToolContext(api, run, lambda kind, data: _emit(run, kind, data))
    if item is None:
        _finish_step(run, step, False, error=f'未知的操作 {call["name"][:60]}')
        _resolve_batch_call(run, _response(call, ok=False, error='沒有這個工具，請改用已宣告的工具。', run=run))
        return 'continue'
    try:
        args, reason, todo = registry.validate_args(item, call.get('args') or {})
    except ValidationError as exc:
        message = registry.error_text(exc)
        _finish_step(run, step, False, error=registry.readable_error(message))
        _resolve_batch_call(run, _response(call, ok=False, error=message, run=run))
        return 'continue'
    # Timeline text names records instead of refs; the model keeps the refs.
    step['reason'], step['todo'] = registry.humanize(reason, ctx), todo
    try:
        step['describe'] = _clip(registry.humanize(registry.describe_step(item, args, ctx) or item.title, ctx), 120)
    except Exception:
        step['describe'] = item.title
    try:
        step['anchor'] = item.anchor(args) if item.anchor else None
    except Exception:
        step['anchor'] = None
    _advance_todos(run, todo)
    if item.needs_project and not run.get('project_id'):
        message = '目前沒有開啟專案，這一步沒有執行'
        _finish_step(run, step, False, error=message)
        _resolve_batch_call(run, _response(
            call, ok=False, error=message, run=run,
            hint='先用 project.open 開啟既有專案，或用 ui.handoff（project.create）請使用者建立。'))
        return 'continue'
    _publish_step(run, step)
    try:
        outcome = item.run(ctx, args)
    except (ToolError, HTTPException, ValueError, ValidationError, KeyError, LookupError) as exc:
        message = registry.error_text(exc)
        # The model reads the whole error; the timeline drops what was written for it.
        _finish_step(run, step, False, error=registry.humanize(registry.readable_error(message), ctx))
        _resolve_batch_call(run, _response(call, ok=False, error=message, hint=getattr(exc, 'hint', ''), run=run))
        return 'continue'
    except Exception:
        # A bug in one tool fails that step only; the model can still change course.
        log.exception('Agent tool %s failed in run %s', item.name, run['id'])
        message = f'{item.title}時發生未預期的錯誤，這一步沒有完成'
        _finish_step(run, step, False, error=message)
        _resolve_batch_call(run, _response(call, ok=False, error=message, run=run,
                                           hint='這是工作站內部錯誤；不要重送相同的呼叫，改用其他做法或在 respond 說明。'))
        return 'continue'
    if item.executor == 'server':
        result = outcome if isinstance(outcome, ToolResult) else ToolResult(data=outcome or {})
        shown = registry.humanize(result.summary, ctx)
        _finish_step(run, step, result.ok, shown, None if result.ok else shown, ui=result.ui)
        _resolve_batch_call(run, _response(call, ok=result.ok, data=result.data, summary=result.summary,
                                           error=None if result.ok else result.summary, image=result.image,
                                           hint=result.hint, run=run))
        return 'continue'
    payload = dict(outcome or {})
    if item.executor == 'client':
        anchor = payload.pop('anchor', None) or step['anchor']
        step.update(status='awaiting_client', anchor=anchor)
        # The page refuses project-scoped commands when it shows another project.
        run['pending'] = {'kind': 'client', 'step_id': step['id'], 'name': item.name, 'args': payload,
                          'page': item.page, 'anchor': anchor, 'describe': step['describe'],
                          'project_id': run.get('project_id'), 'issued_at': time.time(),
                          'timeout': item.timeout or CLIENT_TIMEOUT}
        _publish_step(run, step)
        _set_status(run, 'awaiting_client')
        _emit(run, 'client_command', _public_pending(run['pending']))
        return 'suspend'
    kind = payload.get('kind')
    if kind not in ('question', 'handoff', 'job'):
        message = '暫停工具回傳格式不正確'
        _finish_step(run, step, False, error=message)
        _resolve_batch_call(run, _response(call, ok=False, error=message, run=run))
        return 'continue'
    if kind == 'handoff' and payload.get('anchor'):
        step['anchor'] = payload['anchor']
    if kind == 'job':
        # Shown by the waiting row instead of the j#/s# ref.
        payload['name'] = ctx.label(payload.get('work_kind'), payload.get('id')) or payload.get('label') or ''
    step['status'] = 'awaiting_user' if kind in ('question', 'handoff') else 'waiting'
    run['pending'] = {**payload, 'step_id': step['id'], 'project_id': run.get('project_id'),
                      'issued_at': time.time()}
    _publish_step(run, step)
    _set_status(run, 'waiting_job' if kind == 'job' else 'awaiting_user')
    _emit(run, kind, _public_pending(run['pending']))
    return 'suspend'


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 1] + '…'


def _changes_screen(name: str) -> bool:
    """Browser commands and handoffs other than reads (ui.read_view, ui.focus, validation)."""
    item = registry.TOOLS.get(name)
    return item is not None and item.executor in ('client', 'pause') and item.risk != 'R0'


def _after_failure(run: dict, name: str) -> bool:
    """A call that acts (an edit, compute, a question or handoff) queued behind a
    failed step of its own turn; reads still run."""
    item = registry.TOOLS.get(name)
    if item is None or (item.risk == 'R0' and item.executor != 'pause'):
        return False
    current = max(run.get('model_calls', 1) - 1, 0)
    return any(step.get('call') == current and step['status'] == 'failed' for step in run['steps'])


def _respond_blocked(run: dict) -> bool:
    """True when a reply of the current turn was written before facts it has not seen.

    A failed step, a call refused before a re-read (see _advance), a suspension
    (your answer, a handoff outcome, a job result) or a read earlier in the
    same batch all produce results the model must read before it may reply.
    """
    if run['batch'].get('refused'):
        return True
    current = max(run.get('model_calls', 1) - 1, 0)
    return any(step.get('call') == current and step['tool'] != 'respond' and (
        step['status'] == 'failed' or step.get('executor') == 'pause'
        or (step.get('risk') == 'R0' and step['tool'] not in UNSEEN_EXEMPT))
        for step in run['steps'])


def _effective(usage: dict) -> int:
    return usage['prompt'] - usage['cached'] + usage['output'] + usage['thoughts']


def _meter(run: dict, usage) -> bool:
    """Add token usage (a Gemini turn, a discarded attempt, the custom-node generator)."""
    if not isinstance(usage, dict):
        return False
    added = {key: min(int(usage[key]), 10_000_000) for key in USAGE_KEYS
             if isinstance(usage.get(key), (int, float)) and not isinstance(usage.get(key), bool)
             and math.isfinite(usage[key]) and usage[key] > 0}
    if not added:
        return False
    meter = run['usage']
    for key, value in added.items():
        meter[key] += value
    meter['cached'] = min(meter['cached'], meter['prompt'])
    meter['effective'] = _effective(meter)
    return True


def _allowed(run: dict) -> list[str] | None:
    final = (run['model_calls'] >= MAX_MODEL_CALLS - 1 or len(run['steps']) >= MAX_STEPS
             or _effective(run['usage']) >= TOKEN_BUDGET)
    if final:
        return ['respond']
    if run.get('project_id'):
        return None
    return [item.name for item in registry.TOOLS.values() if not item.needs_project]


def _has_images(history: list) -> bool:
    for content in history:
        for part in content.get('parts', []):
            if 'inlineData' in part or part.get('functionResponse', {}).get('parts'):
                return True
    return False


def _call_model(run: dict, history: list):
    from .agent_tools import prompt

    allowed = _allowed(run)
    final = allowed == ['respond']
    if final:
        # _advance closes the run itself once these attempts are used up.
        run['final_attempts'] = run.get('final_attempts', 0) + 1
    call_index = run['model_calls']
    phase = 'planning' if call_index == 0 else 'summarizing' if final else 'deciding'
    _emit(run, 'thinking', {'call': call_index, 'phase': phase})
    _save(run)
    if final and history and history[-1].get('role') == 'user':
        # Gemini 3 wants instructions inside function responses, not as separate parts.
        last = history[-1]['parts'][-1].get('functionResponse')
        if last is not None:
            last['response']['note'] = (last['response'].get('note', '') + '；本次任務的步驟或 token 預算已用完，請立即呼叫 respond 總結目前進度與下一步。').lstrip('；')
    session = agent_provider.prepare_session(api.ROOT)
    run['model'] = session.model
    turn = None
    for attempt in range(2):
        try:
            turn = agent_gemini.generate(
                session, system=prompt.system_prompt(), contents=history, declarations=registry.declarations(),
                allowed=allowed, thinking_level='medium' if call_index == 0 else 'low',
                include_thoughts=True, media_low=_has_images(history))
            break
        except HTTPException as exc:
            # A discarded reply (e.g. a malformed function call) still cost tokens.
            _meter(run, getattr(exc, 'usage', None))
            if attempt or exc.status_code != 502 or '未回傳可執行' not in str(exc.detail):
                raise
    run['model_calls'] += 1
    usage = run['usage']
    _meter(run, turn.usage)
    usage['calls'] = run['model_calls']
    usage['effective'] = _effective(usage)
    usage['last_cached'] = turn.usage.get('cached', 0)
    _emit(run, 'usage', dict(usage))
    if turn.thoughts:
        thought = {'call': call_index, 'text': turn.thoughts[:4000]}
        run['thoughts'].append(thought)
        _emit(run, 'thought', thought)
    history.append(turn.content)
    if not turn.calls:
        # ANY mode normally forbids this; keep the text as the reply without
        # inventing a function call that the model never made.
        run['final'] = {'message': turn.text or 'J.A.R.V.I.S. 沒有提供回覆，請換個說法再試一次。',
                        'suggestions': [], 'insight': None}
        run['batch'] = None
        return
    run['batch'] = {'calls': turn.calls, 'index': 0, 'responses': []}


def _complete(run: dict, history: list, replied: bool = True):
    final = run.get('final') or {}
    todos = run.get('todos')
    if todos:
        # A reply forced by the step or token limits leaves unfinished work pending.
        cut = bool(run.get('final_attempts'))
        for item in todos:
            if item['status'] == 'active':
                item['status'] = 'pending' if cut else 'done'
        # The reply itself is the plan's last step (explain, report) when only it is left.
        if replied and todos[-1]['status'] == 'pending' and all(item['status'] == 'done' for item in todos[:-1]):
            todos[-1]['status'] = 'done'
        _emit(run, 'todos', {'todos': todos})
    run['pending'] = None
    _emit(run, 'final', final)
    _set_status(run, 'completed')
    _save(run, history)


def _budget_stop(run: dict, history: list):
    """Close a run whose final attempts did not produce a valid reply."""
    left = [item['text'] for item in run.get('todos') or [] if item['status'] != 'done']
    for item in run.get('todos') or []:
        if item['status'] == 'active':
            item['status'] = 'pending'
    message = '這次任務已用完可用的步驟或 token 預算，我先停在這裡；時間軸保留了已完成的步驟。'
    if left:
        message += '\n還沒完成：' + '、'.join(left[:4]) + ('等' if len(left) > 4 else '') + '。'
    message += '\n你可以再送出需求讓我接著做。'
    run['final'] = {'message': message, 'suggestions': ['接著完成剩下的步驟'] if left else [], 'insight': None}
    run['batch'] = None
    _complete(run, history, replied=False)


def _pause_state(run: dict, reason: str) -> bool:
    """Pause an active run, or turn a connection pause into yours; True when changed."""
    if run['status'] in TERMINAL:
        return False
    if run['status'] == 'paused':
        pause = run.get('pause') or {}
        if reason != 'user' or pause.get('reason') != 'client_timeout':
            return False
        # A late or aborted step result must no longer resume the run.
        run['pause'] = {**pause, 'reason': 'user'}
        _emit(run, 'status', {'status': 'paused', 'pause': run['pause'], 'error': run.get('error')})
        return True
    run['pause'] = {'reason': reason, 'resume_status': run['status'], 'at': time.time()}
    _set_status(run, 'paused')
    return True


def _apply_control(run: dict, history: list, action: str) -> bool:
    """Apply a queued pause/cancel at a safe point; True when the loop must stop."""
    if run['status'] in TERMINAL:
        return False
    if action == 'cancel':
        _cancel_state(run)
        _save(run, history)
        _stop_work(run)
        return True
    if action == 'pause':
        if _pause_state(run, 'user'):
            _save(run, history)
        return run['status'] == 'paused'
    return False


def _stop_work(run: dict):
    """Stop the image jobs and video sessions this run started (best effort)."""
    from . import lifecycle, realtime

    for item in run.get('work') or []:
        try:
            if item.get('kind') == 'session':
                realtime.stop_session(item['id'])
            elif item.get('kind') == 'job':
                lifecycle.cancel(item['id'])
        except HTTPException:
            continue  # Already removed.
        except Exception:
            log.exception('Could not stop %s %s of Agent run %s', item.get('kind'), item.get('id'), run['id'])


def _cancel_state(run: dict):
    pending = run.get('pending')
    if pending:
        step = next((item for item in run['steps'] if item['id'] == pending.get('step_id')), None)
        if step and step['status'] not in ('done', 'failed'):
            step.update(status='skipped', ended_at=time.time(), summary='已停止')
            _publish_step(run, step)
    run['pending'] = None
    run['batch'] = None
    run['pause'] = None
    _set_status(run, 'cancelled')


def _advance(run_id: str):
    run, history = _load(run_id)
    while True:
        action = _take_control(run_id)
        if action and _apply_control(run, history, action):
            return
        if run['status'] != 'running':
            _save(run, history)
            return
        batch = run.get('batch')
        if batch and batch['index'] < len(batch['calls']):
            call = batch['calls'][batch['index']]
            if run.get('final'):
                # Calls after respond are acknowledged without running them.
                _resolve_batch_call(run, _response(call, ok=False, error='任務已回覆，未執行'))
                continue
            if call['name'] == 'respond' and _respond_blocked(run):
                # A reply written before seeing results must not hide them.
                _resolve_batch_call(run, _response(call, ok=False, error=RESPOND_WITHHELD))
                continue
            if call['name'] != 'respond' and (batch['index'] >= MAX_BATCH_CALLS or len(run['steps']) >= MAX_STEPS):
                error = ('同一回合的呼叫過多，這個呼叫未執行；請分回合送出。' if batch['index'] >= MAX_BATCH_CALLS
                         else '這次任務的步驟數已達上限，這個呼叫未執行；請用 respond 總結目前進度與下一步。')
                _resolve_batch_call(run, _response(call, ok=False, error=error))
                continue
            if run.get('reread') and _changes_screen(call['name']):
                # After a reload nothing acts on the screen before Gemini has
                # seen it again (a read of this turn counts once its result is
                # back with Gemini), and a reply of this turn waits for this answer.
                batch['refused'] = True
                error = REREAD_WITHHELD if run['reread'] == 'read' else RELOADED_NOT_RUN
                _resolve_batch_call(run, _response(call, ok=False, error=error, run=run))
                continue
            if _after_failure(run, call['name']):
                # Gemini wrote these calls before it saw the failure.
                batch['refused'] = True
                _resolve_batch_call(run, _response(call, ok=False, error=FAILED_NOT_RUN, run=run))
                continue
            if _execute_call(run, call) == 'suspend':
                _save(run, history)
                return
            _save(run, history)
            continue
        if batch:
            history.append({'role': 'user', 'parts': batch['responses']})
            run['batch'] = None
            if run.get('reread') == 'read':
                # Gemini now has the screen read after the reload.
                run.pop('reread')
            if run.get('final'):
                _complete(run, history)
                return
        elif run.get('final'):
            _complete(run, history)
            return
        if run.get('final_attempts', 0) >= MAX_FINAL_ATTEMPTS:
            # The limits are hard: never call Gemini again for this run.
            _budget_stop(run, history)
            return
        _call_model(run, history)
        _save(run, history)


def _advance_safe(run_id: str):
    lock = _lock(run_id)
    if not lock.acquire(blocking=False):
        # Never park a pool worker on a busy run: the holder runs it again.
        with _locks_guard:
            _rerun.add(run_id)
        if not lock.acquire(blocking=False):
            return
    try:
        _advance(run_id)
    except Exception as exc:  # A failed run must never take the service down.
        if isinstance(exc, (HTTPException, ValueError)):
            log.warning('Agent run %s failed: %s', run_id, registry.error_text(exc))
        else:
            log.exception('Agent run %s failed', run_id)
        try:
            run, history = _load(run_id)
        except HTTPException:
            return
        if run['status'] in TERMINAL:
            return
        run['error'] = (registry.error_text(exc) if isinstance(exc, (HTTPException, ValueError))
                        else 'J.A.R.V.I.S. 執行時發生未預期的錯誤，任務已停止。')
        run['pending'] = None
        _emit(run, 'error', {'message': run['error']})
        _set_status(run, 'failed')
        _save(run, history)
    finally:
        _release(run_id, lock)


def schedule(run_id: str):
    _pool.submit(_advance_safe, run_id)


# ---------------------------------------------------------------------------
# Resolving suspended steps

def _resume_with(run_id: str, step_id: str, expected: str, build):
    """Resolve the pending step under the run lock and continue the run."""
    lock = _lock(run_id)
    if not lock.acquire(timeout=10):
        raise HTTPException(409, 'J.A.R.V.I.S. 正在處理上一個步驟，請稍後再試')
    try:
        run, history = _load(run_id)
        pending = run.get('pending')
        if run['status'] in TERMINAL:
            raise HTTPException(409, '這次 J.A.R.V.I.S. 任務已結束')
        if not pending or pending.get('step_id') != step_id or pending.get('kind') != expected:
            raise HTTPException(409, '這個步驟已處理或已過期')
        step = next(item for item in run['steps'] if item['id'] == step_id)
        call = run['batch']['calls'][run['batch']['index']]
        response = build(run, step, call, pending)
        _resolve_batch_call(run, response)
        run['pending'] = None
        _drop_queued(run)
        if run['status'] == 'paused' and (run.get('pause') or {}).get('reason') == 'user':
            # Answering while the user paused only records the answer; resume continues.
            run['pause']['resume_status'] = 'running'
        else:
            # A late client result after a connection timeout proves the page is back.
            run['pause'] = None
            _set_status(run, 'running')
        _save(run, history)
        resume = run['status'] == 'running'
    finally:
        _release(run_id, lock)
    if resume:
        schedule(run_id)
    return snapshot(run)


def _bounded(data: dict) -> dict:
    if len(json.dumps(data, ensure_ascii=False, default=str)) > MAX_PAYLOAD_CHARS:
        raise HTTPException(422, '回傳資料過大')
    return data


def _switched(run: dict, project_id: str) -> str | None:
    """Bind the run to another project; the new digest for the model, when readable."""
    from .agent_tools import digest

    api.load_project(project_id)
    run['project_id'] = project_id
    try:
        text = digest.build(api, ToolContext(api, run))
    except Exception:  # The switch stands; the model can still refresh by itself.
        log.exception('Agent run %s could not build the digest of project %s', run['id'], project_id)
        text = None
    # Project-scoped refs are numbered per project: old ones now name other records.
    run.setdefault('notes', []).append(SWITCHED + ('只用 digest 裡的新參照。' if text else
                                                   '先呼叫 context.refresh 取得新參照。'))
    return text


def _reloaded(run: dict):
    """The tab reloaded during the run and lost its unsaved draft, with the
    edits of the steps it ran before: Gemini is told, the calls it queued behind
    this step are answered unrun (_drop_queued), and nothing acts on the screen
    until it has seen it again (the result of a ui.read_view, see _advance)."""
    run.setdefault('notes', []).append(RELOADED_NOTE)
    run['batch']['reloaded'] = True
    run['reread'] = True


def resolve_client(run_id: str, body: ClientResult):
    data = _bounded(body.data)

    def build(run, step, call, pending):
        model, ui = _model_data(data)
        if body.reloaded:
            _reloaded(run)
        if body.ok and pending.get('name') == 'ui.read_view' and run.get('reread'):
            # The page always reads afresh after a reload, so edits may run
            # again once this batch, with the read, is back with Gemini.
            run['reread'] = 'read'
        # The custom-node generator is a separate Gemini call; meter it here.
        if _meter(run, ui.pop('usage', None)):
            _emit(run, 'usage', dict(run['usage']))
        if body.ok and pending.get('name') == 'project.open':
            target = (pending.get('args') or {}).get('project_id')
            if isinstance(target, str) and target and target != run.get('project_id'):
                text = _switched(run, target)
                if text:
                    model['digest'] = text
        ctx = ToolContext(api, run)
        model = _alias_ids(ctx, model, str(pending.get('name', '')).startswith('label.'))
        # Browser texts already name records (never refs); instructions written
        # for Gemini in an error stay out of the timeline.
        _finish_step(run, step, body.ok, body.summary, registry.readable_error(body.error), ui=ui or None)
        return _response(call, ok=body.ok, data=model, summary=body.summary, error=body.error, run=run)
    return _resume_with(run_id, body.step_id, 'client', build)


def resolve_answer(run_id: str, body: Answer):
    def build(run, step, call, pending):
        if body.reloaded:
            _reloaded(run)
        _finish_step(run, step, True, f'你的回答：{body.answer[:80]}')
        return _response(call, ok=True, data={'answer': body.answer.strip()}, run=run)
    return _resume_with(run_id, body.step_id, 'question', build)


def _persisted(run: dict, target: str, values: dict) -> dict:
    """What a completed save stored, read back from the project, so the reply
    states your values instead of the ones Gemini suggested."""
    from . import lifecycle
    from .agent_tools.digest import rule_facts

    try:
        if target in ('calibration.save', 'calibration.adjust'):
            project = api.load_project(run['project_id'])
            calibration = next((item for item in project.calibrations.values()
                                if item.get('job_id') == values.get('job_id')), project.calibration)
            if calibration:
                return {'rules': rule_facts(calibration.get('method') or project.method, calibration.get('rules'))}
        elif target == 'version.publish' and isinstance(values.get('version_id'), str):
            return {'name': lifecycle.record('versions', run['project_id'], values['version_id'])['name']}
    except Exception:  # The outcome stands; the model can still read the project.
        log.exception('Agent run %s could not read back what %s saved', run['id'], target)
    return {}


def resolve_handoff(run_id: str, body: HandoffOutcome):
    from .agent_tools.ui import HANDOFF_TARGETS

    data = _bounded(body.data)

    def build(run, step, call, pending):
        done = body.outcome == 'done'
        target = str(pending.get('target', ''))
        values = {key: value for key, value in data.items() if isinstance(value, (str, int, float, bool))}
        reported = values.get('project_id')
        # The action as the callout names it (not always the button's text), so
        # replies name it as you saw it.
        action = HANDOFF_TARGETS.get(target, ('', '', ''))[2]
        facts = {'outcome': body.outcome, **({'action': action} if action else {})}
        summary = '你已完成這個操作' if done else '你選擇略過這一步'
        if body.reloaded:
            _reloaded(run)
        digest_text = None
        if done and isinstance(reported, str) and reported and reported != run.get('project_id'):
            if target == 'project.create' or not run.get('project_id'):
                digest_text = _switched(run, reported)
            else:
                # The page showed another project: its ids mean nothing for this run.
                values = {}
                facts['outcome'] = 'other_project'
                summary = '你是在另一個專案完成這個操作，這次任務的專案沒有變更'
                run.setdefault('notes', []).append(
                    '使用者是在另一個專案按下這個按鈕，本次任務的專案沒有變更，不可當作已完成；'
                    '需要時先用 ui.read_view 確認畫面，並請使用者切回原專案。')
        if done:
            ctx = ToolContext(api, run)
            aliased = _alias_ids(ctx, values, target.startswith('label.'))
            facts.update({key: value for key, value in aliased.items() if key not in ('outcome', 'action')})
            if facts['outcome'] == 'done':
                facts.update(_persisted(run, target, values))
        if digest_text:
            facts['digest'] = digest_text
        _finish_step(run, step, True, summary)
        return _response(call, ok=True, data=facts, run=run)
    return _resume_with(run_id, body.step_id, 'handoff', build)


def _resolve_job(run_id: str):
    from .agent_tools import compute

    lock = _lock(run_id)
    if not lock.acquire(timeout=1):
        return
    resume = False
    try:
        run, history = _load(run_id)
        pending = run.get('pending')
        if run['status'] != 'waiting_job' or not pending or pending.get('kind') != 'job':
            return
        ctx = ToolContext(api, run, lambda kind, data: _emit(run, kind, data))
        try:
            state = compute.work_state(ctx, pending['work_kind'], pending['id'])
        except Exception as exc:
            state = {'terminal': True, 'status': 'unknown', 'error': registry.error_text(exc)}
        progress = {key: state.get(key) for key in ('status', 'progress', 'total', 'stage')}
        if progress != pending.get('last'):
            pending['last'] = progress
            _emit(run, 'progress', {'step_id': pending['step_id'], **progress})
        timed_out = time.time() >= pending.get('deadline', 0)
        if not state.get('terminal') and not timed_out:
            _save(run)
            return
        step = next(item for item in run['steps'] if item['id'] == pending['step_id'])
        call = run['batch']['calls'][run['batch']['index']]
        if state.get('terminal'):
            try:
                summary = compute.wait_summary(ctx, pending['work_kind'], pending['id'])
            except Exception as exc:
                summary = {'status': state.get('status'), 'error': registry.error_text(exc)}
            label = {'completed': '已完成', 'failed': '失敗', 'cancelled': '已取消', 'stopped': '已停止'}.get(
                state.get('status'), state.get('status') or '已結束')
            _finish_step(run, step, True, f'{pending.get("label") or "工作"}{label}')
            response = _response(call, ok=True, data=summary, run=run)
        else:
            _finish_step(run, step, True, '等待逾時，工作仍在執行')
            # The marker wins over the job's own status (queued/running).
            response = _response(call, ok=True, run=run, data={
                **progress, 'status': 'still_running', 'job_status': progress.get('status')})
        _resolve_batch_call(run, response)
        run['pending'] = None
        _drop_queued(run)
        _set_status(run, 'running')
        _save(run, history)
        resume = True
    finally:
        _release(run_id, lock)
    if resume:
        schedule(run_id)


def _watch():
    while True:
        time.sleep(2)
        try:
            with api.db() as connection:
                rows = connection.execute(
                    "SELECT id,status,body FROM agent_runs WHERE status IN ('awaiting_client','waiting_job')").fetchall()
        except Exception:
            log.exception('Agent run watcher could not list waiting runs')
            continue
        for row in rows:
            # One broken run must not stop the others from being watched.
            try:
                if row['status'] == 'waiting_job':
                    _resolve_job(row['id'])
                    continue
                pending = json.loads(row['body']).get('pending') or {}
                issued = pending.get('issued_at')
                limit = pending.get('timeout') or CLIENT_TIMEOUT
                if isinstance(issued, (int, float)) and time.time() - issued > limit:
                    _pause(row['id'], 'client_timeout', expect=(pending.get('step_id'), issued))
            except Exception:
                log.exception('Agent run watcher failed for run %s', row['id'])


# ---------------------------------------------------------------------------
# Control

def _pause(run_id: str, reason: str, expect: tuple | None = None):
    """Pause a run. `expect` (step_id, issued_at) makes it a timeout pause that
    only applies while that exact client command is still unanswered."""
    lock = _lock(run_id)
    if not lock.acquire(timeout=0.2):
        if expect is not None:
            return  # The watcher retries on its next tick with fresh data.
        # Applied by the running advance at its next safe point.
        _queue_control(run_id, 'pause')
        schedule(run_id)
        return
    try:
        run, _ = _load(run_id)
        if expect is not None:
            pending = run.get('pending') or {}
            if run['status'] != 'awaiting_client' or (pending.get('step_id'), pending.get('issued_at')) != expect:
                return
        if _pause_state(run, reason):
            _save(run)
    finally:
        _release(run_id, lock)


def pause(run_id: str):
    _load(run_id)
    _pause(run_id, 'user')
    return snapshot(_load(run_id)[0])


def cancel(run_id: str):
    run, _ = _load(run_id)
    if run['status'] in TERMINAL:
        return snapshot(run)
    lock = _lock(run_id)
    if not lock.acquire(timeout=0.2):
        # Applied before any further step; the snapshot reports it as control_pending.
        _queue_control(run_id, 'cancel')
        schedule(run_id)
        return snapshot(run)
    try:
        run, history = _load(run_id)
        if run['status'] not in TERMINAL:
            _take_control(run_id)
            _cancel_state(run)
            _save(run)
            _stop_work(run)
        return snapshot(run)
    finally:
        _release(run_id, lock)


def _drop_paused_calls(run: dict, error: str = PAUSED_NOT_RUN):
    """Answer what Gemini chose before your pause (or a reload) without running it.

    The browser command still pending (it never ran, or its result never came)
    and the rest of the batch get `error`, once each and in order, so the run
    goes back to Gemini, which reads the screen again first.
    """
    pending = run.get('pending')
    if pending and pending.get('kind') == 'client':
        step = next((item for item in run['steps'] if item['id'] == pending.get('step_id')), None)
        if step and step['status'] not in ('done', 'failed', 'skipped'):
            # The timeline names no tools: only the first clause is shown.
            _finish_step(run, step, False, error=error.split('；')[0])
        run['pending'] = None
    batch = run.get('batch')
    if not batch or run.get('final'):
        return
    while batch['index'] < len(batch['calls']):
        call = batch['calls'][batch['index']]
        if call['name'] == 'respond' and run.get('final_attempts', 0) >= MAX_FINAL_ATTEMPTS:
            break  # Gemini may not reply again: its last reply is still delivered.
        _resolve_batch_call(run, _response(call, ok=False, error=error, run=run))
    if run.get('notes') and batch['responses']:
        # Nothing was left unrun: the note rides on the last result Gemini has
        # not seen yet, so it arrives before Gemini decides again.
        payload = batch['responses'][-1]['functionResponse']['response']
        payload['note'] = '；'.join(([payload['note']] if payload.get('note') else []) + run.pop('notes'))[:400]


def _drop_queued(run: dict):
    """Once a step resolves, answer the calls Gemini queued behind it unrun
    when the page reloaded meanwhile (_reloaded), or when 繼續 restored a
    question, handoff or job wait that you paused (exactly as when you resolve
    it while still paused)."""
    batch = run['batch']
    paused = batch.pop('paused', False)
    if batch.pop('reloaded', False):
        _drop_paused_calls(run, RELOADED_NOT_RUN)
    elif paused:
        _drop_paused_calls(run)


def resume(run_id: str):
    if _take_control(run_id, only='pause'):
        # The pause was still queued: dropping it is the whole resume.
        run = _load(run_id)[0]
        if run['status'] != 'paused':
            return snapshot(run)
    lock = _lock(run_id)
    if not lock.acquire(timeout=10):
        raise HTTPException(409, 'J.A.R.V.I.S. 正在處理上一個步驟，請稍後再試')
    try:
        # Never drop a queued cancel; only a pause that is now moot.
        _take_control(run_id, only='pause')
        run, history = _load(run_id)
        if run['status'] != 'paused':
            return snapshot(run)
        target = (run.get('pause') or {}).get('resume_status', 'running')
        reason = (run.get('pause') or {}).get('reason')
        run['pause'] = None
        run.setdefault('notes', []).append('使用者剛才暫停或接手過畫面；若要修改畫面草稿，先用 ui.read_view 確認目前狀態。'
                                           if reason == 'user' else '畫面曾中斷連線；必要時先用 ui.read_view 確認狀態。')
        pending = run.get('pending')
        if reason == 'user' and target in ('running', 'awaiting_client'):
            # You may have changed the screen while paused: Gemini's earlier
            # choices are answered unrun instead of being carried out now.
            _drop_paused_calls(run)
            _set_status(run, 'running')
        elif target == 'awaiting_client' and pending:
            pending['issued_at'] = time.time()
            _set_status(run, 'awaiting_client')
            _emit(run, 'client_command', _public_pending(pending))
        elif target in ('awaiting_user', 'waiting_job') and pending:
            if reason == 'user':
                # Your answer, handoff or the job still resumes the run; what
                # Gemini queued behind it is dropped (_drop_queued).
                run['batch']['paused'] = True
            _set_status(run, target)
            _emit(run, pending['kind'], _public_pending(pending))
        else:
            _set_status(run, 'running')
        _save(run)
        go = run['status'] == 'running'
    finally:
        _release(run_id, lock)
    if go:
        schedule(run_id)
    return snapshot(run)


# ---------------------------------------------------------------------------
# Starting runs

def _conversation_summary(conversation_id: str, project_id: str | None) -> str:
    with api.db() as connection:
        rows = connection.execute(
            'SELECT body FROM agent_runs WHERE conversation_id=? ORDER BY rowid DESC LIMIT 4',
            (conversation_id,)).fetchall()
    lines = []
    for row in reversed(rows):
        previous = json.loads(row['body'])
        if previous.get('project_id') != project_id:
            continue
        reply = (previous.get('final') or {}).get('message') or {
            'cancelled': '（使用者停止了這次任務）', 'failed': f'（失敗：{previous.get("error") or ""}）',
            'interrupted': '（任務中斷）'}.get(previous['status'], '（未完成）')
        lines.append(f'- 你：{previous["goal"][:200]}\n  J.A.R.V.I.S.：{reply[:300]}')
    return '\n'.join(lines)


def _view_text(view: dict) -> str:
    facts = [f'頁面={view.get("page")}' + (f'/{view["flow_editor"]}' if view.get('flow_editor') else '')]
    if view.get('method'):
        facts.append(f'方法={view["method"]}')
    if view.get('mode'):
        facts.append(f'模式={view["mode"]}')
    if view.get('dirty'):
        facts.append('有未保存草稿')
    if view.get('selected_node'):
        facts.append(f'選取節點={view["selected_node"]}')
    if view.get('flow_chain'):
        facts.append('模型流程=' + '→'.join(view['flow_chain'][:40]))
    if view.get('results_open'):
        facts.append('結果視窗開啟中')
    for key in ('pipeline', 'label', 'realtime'):
        if view.get(key):
            facts.append(f'{key}=' + json.dumps(view[key], ensure_ascii=False, separators=(',', ':'))[:600])
    return '；'.join(facts)


def start(project_id: str | None, conversation_id: str, message: str, view: RunView, allow_images: bool,
          images: list[dict]) -> dict:
    from .agent_tools import digest

    if project_id:
        api.load_project(project_id)
    agent_provider.prepare_session(api.ROOT)
    with api.db() as connection:
        busy = connection.execute(
            "SELECT id FROM agent_runs WHERE conversation_id=? AND status IN ('running','awaiting_client','awaiting_user','waiting_job','paused')",
            (conversation_id,)).fetchone()
    if busy:
        raise HTTPException(409, '這段對話還有進行中的 J.A.R.V.I.S. 任務，請等待完成或先停止')
    now = time.time()
    run = {'id': api.uid(), 'project_id': project_id, 'conversation_id': conversation_id, 'status': 'running',
           'created_at': now, 'updated_at': now, 'goal': message, 'view': view.model_dump(),
           'allow_images': allow_images, 'attachments': len(images), 'model': None, 'todos': [], 'steps': [],
           'thoughts': [], 'usage': {'calls': 0, 'prompt': 0, 'cached': 0, 'output': 0, 'thoughts': 0,
                                     'effective': 0, 'last_cached': 0, 'budget': TOKEN_BUDGET},
           'pending': None, 'batch': None, 'final': None, 'error': None, 'pause': None, 'seq': 0,
           'work': [], 'notes': [], 'model_calls': 0}
    ctx = ToolContext(api, run)
    view_facts = dict(run['view'])
    for key in ('pipeline', 'realtime'):
        if view_facts.get(key):
            view_facts[key] = _alias_ids(ctx, view_facts[key], False)
    if view_facts.get('label'):
        view_facts['label'] = _alias_ids(ctx, view_facts['label'], True)
    sections = ['[專案狀態]', digest.build(api, ctx) if project_id else '目前沒有開啟任何專案。',
                '[目前畫面]', _view_text(view_facts)]
    summary = _conversation_summary(conversation_id, project_id)
    if summary:
        sections += ['[先前對話]', summary]
    sections += ['[使用者需求]', message or '請參考附上的圖片。']
    if images:
        sections.append(f'（附上 {len(images)} 張參考圖片，只用來理解需求，不會加入任何資料集）')
    parts: list[dict] = [{'text': '\n'.join(sections)}]
    parts += [{'inlineData': {'mimeType': image['mime_type'], 'data': image['data']}} for image in images]
    history = [{'role': 'user', 'parts': parts}]
    _emit(run, 'status', {'status': 'running', 'pause': None, 'error': None})
    _save(run, history, insert=True)
    schedule(run['id'])
    return snapshot(run)


def recover():
    with api.db() as connection:
        rows = connection.execute(
            "SELECT body FROM agent_runs WHERE status NOT IN ('completed','failed','cancelled','interrupted')").fetchall()
    for row in rows:
        run = json.loads(row['body'])
        run['error'] = '服務重新啟動，這次 J.A.R.V.I.S. 任務已中止；需要時請重新送出。'
        run['pending'] = None
        _emit(run, 'error', {'message': run['error']})
        _set_status(run, 'interrupted')
        _save(run)


def register(app, module):
    global api, router, _watcher_started
    api = module
    with api.db() as connection:
        connection.executescript('''
            CREATE TABLE IF NOT EXISTS agent_runs(
                id TEXT PRIMARY KEY, project_id TEXT, conversation_id TEXT NOT NULL,
                status TEXT NOT NULL, body TEXT NOT NULL, history TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS idx_agent_runs_conversation ON agent_runs(conversation_id);
            CREATE INDEX IF NOT EXISTS idx_agent_runs_status ON agent_runs(status);
            CREATE TABLE IF NOT EXISTS agent_run_events(
                run_id TEXT NOT NULL, seq INTEGER NOT NULL, body TEXT NOT NULL, PRIMARY KEY(run_id, seq));
        ''')
    from . import agent_tools  # noqa: F401  Registers every tool module.
    recover()
    router = APIRouter(route_class=RunRoute)

    @router.get('/api/agent/tools')
    def tools_route():
        return registry.catalogue()

    @router.post('/api/agent/runs')
    async def start_route(
        message: str = Form(default='', max_length=4000),
        conversation_id: str = Form(min_length=8, max_length=80),
        project_id: str | None = Form(default=None, min_length=1, max_length=80),
        view: str = Form(default='{}', max_length=24000),
        allow_images: bool = Form(default=False),
        files: list[UploadFile] = File(default=[]),
    ):
        from .workflow_agent import MAX_IMAGE_BYTES
        from .agent_tools.images import compact_jpeg

        if not CONVERSATION.match(conversation_id):
            raise HTTPException(422, '對話識別碼格式不正確')
        message = message.strip()
        if len(files) > 4:
            raise HTTPException(422, '每次最多附上 4 張參考圖片')
        if not message and not files:
            raise HTTPException(422, '請描述你要 J.A.R.V.I.S. 做什麼')
        try:
            parsed_view = RunView.model_validate_json(view)
        except ValidationError:
            raise HTTPException(422, '目前畫面資訊格式不正確，請重新整理頁面') from None
        images = []
        try:
            for file in files:
                data = await file.read(MAX_IMAGE_BYTES + 1)
                if not data or len(data) > MAX_IMAGE_BYTES:
                    raise HTTPException(422, '每張參考圖片需有內容，且不可超過 8 MB')
                try:
                    images.append(await run_in_threadpool(compact_jpeg, data))
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
        finally:
            for file in files:
                await file.close()
        return await run_in_threadpool(start, project_id, conversation_id, message, parsed_view,
                                       allow_images, images)

    @router.get('/api/agent/runs/{run_id}')
    def get_route(run_id: str):
        return snapshot(_load(run_id)[0])

    @router.get('/api/agent/runs/{run_id}/events')
    async def events_route(run_id: str, after: int = 0, wait: float = 15):
        await run_in_threadpool(_status, run_id)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + min(max(wait, 0), 25)
        events = await run_in_threadpool(_events_after, run_id, max(after, 0))
        while not events and loop.time() < deadline:
            await asyncio.sleep(.25)
            events = await run_in_threadpool(_events_after, run_id, max(after, 0))
        if events:
            # Coalesce bursts (step + command + status) into one response.
            await asyncio.sleep(.06)
            more = await run_in_threadpool(_events_after, run_id, events[-1]['seq'])
            events += more
        status, seq = await run_in_threadpool(_status, run_id)
        return {'events': events, 'status': status, 'seq': seq}

    @router.post('/api/agent/runs/{run_id}/client-result')
    def client_route(run_id: str, body: ClientResult):
        return resolve_client(run_id, body)

    @router.post('/api/agent/runs/{run_id}/answer')
    def answer_route(run_id: str, body: Answer):
        return resolve_answer(run_id, body)

    @router.post('/api/agent/runs/{run_id}/handoff')
    def handoff_route(run_id: str, body: HandoffOutcome):
        return resolve_handoff(run_id, body)

    @router.post('/api/agent/runs/{run_id}/pause')
    def pause_route(run_id: str):
        return pause(run_id)

    @router.post('/api/agent/runs/{run_id}/resume')
    def resume_route(run_id: str):
        return resume(run_id)

    @router.post('/api/agent/runs/{run_id}/cancel')
    def cancel_route(run_id: str):
        return cancel(run_id)

    @router.get('/api/agent/conversations/{conversation_id}/runs')
    def conversation_route(conversation_id: str):
        if not CONVERSATION.match(conversation_id):
            raise HTTPException(422, '對話識別碼格式不正確')
        with api.db() as connection:
            rows = connection.execute(
                'SELECT body FROM agent_runs WHERE conversation_id=? ORDER BY rowid DESC LIMIT 20',
                (conversation_id,)).fetchall()
        return [snapshot(json.loads(row['body'])) for row in reversed(rows)]

    app.include_router(router)
    if not _watcher_started:
        _watcher_started = True
        threading.Thread(target=_watch, name='agent-run-watch', daemon=True).start()
