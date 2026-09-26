"""SQLite-backed proposals, at-most-once submissions and work status references."""
from __future__ import annotations

import json
import time
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .agent_actions import ValidatedAction, revalidate_action

router = APIRouter()
api = None
ACTIVE = {'pending', 'running'}


class AgentTask(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str
    project_id: str
    proposal_id: str
    idempotency_key: str
    status: Literal['pending', 'running', 'completed', 'failed', 'cancelled', 'interrupted']
    operation: Literal['run_images', 'run_video']
    summary: str
    args: dict
    resource_fingerprints: dict[str, str]
    job_id: str | None = None
    session_id: str | None = None
    progress: int = 0
    total: int | None = None
    stage: str = 'pending'
    error: str | None = None
    cancel_requested: bool = False
    result_source: dict | None = None
    events: list[dict] = Field(default_factory=list)
    created_at: float
    updated_at: float


class SubmitRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    proposal_id: str = Field(min_length=1, max_length=128)
    idempotency_key: str = Field(min_length=1, max_length=128)


def register(app, module):
    global api
    api = module
    with api.db() as connection:
        connection.executescript('''
            CREATE TABLE IF NOT EXISTS agent_proposals(
                id TEXT PRIMARY KEY, project_id TEXT NOT NULL, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS agent_tasks(
                id TEXT PRIMARY KEY, project_id TEXT NOT NULL, proposal_id TEXT NOT NULL UNIQUE,
                idempotency_key TEXT NOT NULL UNIQUE, status TEXT NOT NULL, body TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS idx_agent_tasks_project ON agent_tasks(project_id);
            CREATE TABLE IF NOT EXISTS agent_task_keys(
                idempotency_key TEXT PRIMARY KEY, project_id TEXT NOT NULL,
                proposal_id TEXT NOT NULL, task_id TEXT NOT NULL);
        ''')
    recover_tasks(api)
    app.include_router(router)


def save_proposal(api, action: ValidatedAction) -> ValidatedAction:
    api.load_project(action.project_id)
    with api.db() as connection:
        old = connection.execute('SELECT body FROM agent_proposals WHERE id=?', (action.proposal_id,)).fetchone()
        if old:
            if ValidatedAction.model_validate_json(old['body']) != action:
                raise HTTPException(409, '已保存的測試建議不可覆寫')
        else:
            connection.execute('INSERT INTO agent_proposals VALUES(?,?,?)',
                               (action.proposal_id, action.project_id, action.model_dump_json()))
    return action


def load_proposal(api, pid, proposal_id):
    api.load_project(pid)
    with api.db() as connection:
        row = connection.execute('SELECT body FROM agent_proposals WHERE id=? AND project_id=?',
                                 (proposal_id, pid)).fetchone()
    if row is None:
        raise HTTPException(404, '找不到此專案的測試建議')
    return ValidatedAction.model_validate_json(row['body'])


def _load(api, task_id):
    with api.db() as connection:
        row = connection.execute('SELECT body FROM agent_tasks WHERE id=?', (task_id,)).fetchone()
    if row is None:
        raise HTTPException(404, '找不到 Agent 任務')
    task = AgentTask.model_validate_json(row['body'])
    api.load_project(task.project_id)
    return task


def _write(connection, task):
    connection.execute('UPDATE agent_tasks SET status=?,body=? WHERE id=?',
                       (task.status, task.model_dump_json(), task.id))


def _event(task, kind, message, *, evidence=None):
    task.events.append({'id': f'{task.id}:{len(task.events)}', 'at': time.time(),
                        'kind': kind, 'message': message, 'evidence': evidence})
    task.events = task.events[-100:]


def _save(api, task):
    task.updated_at = time.time()
    with api.db() as connection:
        _write(connection, task)
    return task


def bind_work(api, task_id, kind, work):
    """Commit task linkage and the queued work together, before any launch."""
    if kind not in ('job', 'session'):
        raise ValueError('未知的任務工作類型')
    with api.lock:
        task = _load(api, task_id)
        if task.status != 'pending' or task.job_id or task.session_id:
            raise HTTPException(409, '此任務已綁定工作，不可重複啟動')
        if work['project_id'] != task.project_id or work.get('agent_task_id') != task.id:
            raise HTTPException(409, '工作與 Agent 任務歸屬不符')
        expected = 'job' if task.operation == 'run_images' else 'session'
        if kind != expected:
            raise ValueError('工作類型與已提交任務不符')
        setattr(task, f'{kind}_id', work['id'])
        task.status = 'running'
        task.stage = work.get('stage', work['status'])
        task.total = work.get('total')
        task.result_source = {'project_id': task.project_id, 'kind': kind, 'resource_id': work['id']}
        _event(task, 'bound', '工作已綁定，正在啟動', evidence=task.result_source)
        task.updated_at = time.time()
        table = 'jobs' if kind == 'job' else 'realtime_sessions'
        with api.db() as connection:
            connection.execute(f'INSERT INTO {table} VALUES(?,?,?)',
                               (work['id'], task.project_id, json.dumps(work, ensure_ascii=False, allow_nan=False)))
            _write(connection, task)
        return task


def _work(api, task):
    if task.job_id:
        return api.get_job(task.job_id), 'job'
    if task.session_id:
        from .realtime import _get
        return _get(task.session_id), 'session'
    return None, None


def _sync(api, task, *, recovering=False):
    if task.status not in ACTIVE:
        return task
    previous = task.model_dump()
    try:
        work, kind = _work(api, task)
    except HTTPException:
        work, kind = None, None
    if work is None:
        if recovering or task.job_id or task.session_id:
            task.status = 'interrupted'
            task.error = '無法證明工作未啟動；任務已中斷，不會自動重新執行'
    elif work.get('agent_task_id') != task.id or work['project_id'] != task.project_id:
        task.status = 'interrupted'
        task.error = '工作關聯不一致，已停止追蹤此任務'
    else:
        status = work['status']
        task.status = ('interrupted' if work.get('interrupted') else
                       'running' if status in ('queued', 'starting', 'running', 'stopping') else
                       'cancelled' if status in ('cancelled', 'stopped') else
                       status if status in ('completed', 'failed') else 'interrupted')
        if recovering and task.status == 'running':
            task.status = 'interrupted'
        task.progress = work.get('progress', 0) if kind == 'job' else work.get('processed_frames', 0)
        task.total = work.get('total')
        task.stage = work.get('stage', status)
        task.error = work.get('error')
        task.cancel_requested = task.cancel_requested or bool(work.get('cancel_requested'))
    if task.status == 'interrupted' and not task.error:
        task.error = '服務或工作已中斷，不會自動重新執行'
    if task.status != previous['status']:
        _event(task, task.status, task.error or f'工作狀態：{task.status}', evidence=task.result_source)
    if task.model_dump() != previous:
        return _save(api, task)
    return task


def get_task(api, task_id) -> AgentTask:
    with api.lock:
        return _sync(api, _load(api, task_id))


def list_tasks(api, pid):
    api.load_project(pid)
    with api.lock:
        with api.db() as connection:
            rows = connection.execute('SELECT body FROM agent_tasks WHERE project_id=? ORDER BY rowid DESC', (pid,)).fetchall()
        return [_sync(api, AgentTask.model_validate_json(row['body'])) for row in rows]


def recover_tasks(api):
    with api.lock:
        with api.db() as connection:
            rows = connection.execute("SELECT body FROM agent_tasks WHERE status IN ('pending','running')").fetchall()
        for row in rows:
            task = AgentTask.model_validate_json(row['body'])
            _sync(api, task, recovering=True)


def submit_task(api, pid, proposal_id, idempotency_key) -> AgentTask:
    request = SubmitRequest(proposal_id=proposal_id, idempotency_key=idempotency_key)
    with api.lock:
        api.load_project(pid)
        with api.db() as connection:
            previous = connection.execute('SELECT * FROM agent_task_keys WHERE idempotency_key=?', (request.idempotency_key,)).fetchone()
            if previous:
                if previous['project_id'] != pid or previous['proposal_id'] != proposal_id:
                    raise HTTPException(409, '此提交識別碼已用於其他任務')
                task_id = previous['task_id']
            else:
                task_id = None
        if task_id:
            return get_task(api, task_id)
        action = load_proposal(api, pid, proposal_id)
        with api.db() as connection:
            prior = connection.execute('SELECT id FROM agent_tasks WHERE proposal_id=?', (proposal_id,)).fetchone()
            if prior:
                task_id = prior['id']
                connection.execute('INSERT INTO agent_task_keys VALUES(?,?,?,?)', (idempotency_key, pid, proposal_id, task_id))
        if task_id:
            return get_task(api, task_id)
        from .agent_capabilities import require_execution_enabled
        require_execution_enabled(api)
        revalidate_action(api, action)
        now = time.time()
        task = AgentTask(id=api.uid(), project_id=pid, proposal_id=proposal_id,
                         idempotency_key=idempotency_key, status='pending', operation=action.operation,
                         summary=action.summary, args=action.args, resource_fingerprints=action.resource_fingerprints,
                         created_at=now, updated_at=now)
        _event(task, 'submitted', '使用者已提交此測試')
        with api.db() as connection:
            connection.execute('INSERT INTO agent_tasks VALUES(?,?,?,?,?,?)',
                               (task.id, pid, proposal_id, idempotency_key, task.status, task.model_dump_json()))
            connection.execute('INSERT INTO agent_task_keys VALUES(?,?,?,?)', (idempotency_key, pid, proposal_id, task.id))
        from .agent_execution import execute_action
        return execute_action(api, action, task.id)


def cancel_task(api, task_id) -> AgentTask:
    with api.lock:
        task = get_task(api, task_id)
        if task.status not in ACTIVE:
            return task
        work, kind = _work(api, task)
        if work is None:
            task.status = 'interrupted'
            task.error = '工作尚未可靠綁定，無法取消；不會重新提交'
            return _save(api, task)
        if work.get('agent_task_id') != task.id or work['project_id'] != task.project_id:
            raise HTTPException(409, '工作不屬於此 Agent 任務')
        if not task.cancel_requested:
            task.cancel_requested = True
            _event(task, 'cancel_requested', '已要求停止此任務的工作', evidence=task.result_source)
            _save(api, task)
        if kind == 'job':
            from .lifecycle import cancel
            cancel(task.job_id)
        else:
            from .realtime import stop_session
            stop_session(task.session_id)
        return get_task(api, task.id)


@router.post('/api/projects/{pid}/agent/tasks')
def submit_route(pid: str, body: SubmitRequest):
    return submit_task(api, pid, body.proposal_id, body.idempotency_key)


@router.get('/api/projects/{pid}/agent/tasks')
def list_route(pid: str):
    return list_tasks(api, pid)


@router.get('/api/agent/tasks/{task_id}')
def get_route(task_id: str):
    return get_task(api, task_id)


@router.post('/api/agent/tasks/{task_id}/cancel')
def cancel_route(task_id: str):
    return cancel_task(api, task_id)
