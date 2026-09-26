"""Dispatch submitted, revalidated proposals to the existing workstation engines."""
from fastapi import HTTPException

from .agent_actions import ValidatedAction, revalidate_action


def execute_action(api, action: ValidatedAction, task_id: str):
    from . import agent_tasks as tasks, lifecycle, realtime
    with api.lock:
        task = tasks._load(api, task_id)
        saved = tasks.load_proposal(api, task.project_id, task.proposal_id)
        if saved != action or task.project_id != action.project_id:
            raise HTTPException(409, '操作與已保存的提交不符')
        if task.status != 'pending' or task.job_id or task.session_id:
            return tasks.get_task(api, task_id)
        try:
            from .agent_capabilities import require_execution_enabled
            require_execution_enabled(api)
            draft = revalidate_action(api, saved)
            if draft.operation == 'run_images':
                lifecycle.start_version_run(action.project_id, draft.version_id, draft.image_ids, agent_task_id=task_id)
            else:
                realtime.start_session_work(action.project_id,
                    realtime.StartRequest(pipeline_id=draft.pipeline_id,
                                          source=realtime.Source(kind='video', video_id=draft.video_id)),
                    agent_task_id=task_id)
        except Exception as exc:
            task = tasks._load(api, task_id)
            if task.job_id or task.session_id:
                # A bound worker may have started even if the response was lost.
                # Its durable record is authoritative; never repeat dispatch.
                task = tasks._sync(api, task)
            else:
                task.status = 'failed'
                task.error = str(getattr(exc, 'detail', exc))[:1000]
            tasks._event(task, 'dispatch_error', task.error or '啟動回覆中斷，依已綁定工作追蹤狀態；不會重新提交', evidence=task.result_source)
            return tasks._save(api, task)
        return tasks.get_task(api, task_id)
