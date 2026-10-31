"""Compute that persists nothing except job/session records: tests, previews, waits, cancels.

Also exports work_state() and wait_summary(), which backend/agent_runs.py
polls while a jobs.wait step is pending.
"""
from collections import Counter
import time
from typing import Literal

from fastapi import HTTPException
from pydantic import Field, model_validator

from .. import lifecycle, pipelines, realtime
from .digest import (ACTIVE_JOB, ACTIVE_SESSION, SESSION_STATUS, STAGE_NAMES, clean_error, image_membership,
                     job_label, num, ref, require_idle, short, split_label)
from .registry import Args, ToolContext, ToolError, ToolResult, tool
from .results import (job_result_facts, metric_facts, node_labels, resolve_work, result_context, session_facts,
                      status_facts, training_facts)


MAX_IMAGES = 500


def _start_failed(ctx: ToolContext, exc: HTTPException) -> ToolError:
    if exc.status_code == 409:
        try:
            require_idle(ctx)
        except ToolError as busy:
            return busy
    return ToolError(clean_error(exc))


# ---------------------------------------------------------------------------
# Saved-version image tests

class InferenceArgs(Args):
    version: str
    images: list[str] | None = Field(default=None, min_length=1, max_length=MAX_IMAGES)
    set: Literal['test', 'calibration', 'all'] | None = None

    @model_validator(mode='after')
    def one_source(self):
        if (self.images is None) == (self.set is None):
            raise ValueError('images 與 set 必須擇一提供')
        return self


def _sources(pid: str, version: dict) -> tuple[set, set, str | None]:
    """Ids and hashes that already trained or calibrated this version (never test images)."""
    artifact = lifecycle.record('artifacts', pid, version['artifact_id'])
    sources = list(artifact.get('sources') or []) + list(version.get('calibration_sources') or [])
    golden = (version.get('recipe') or {}).get('golden_id')
    return {item.get('id') for item in sources}, {item.get('sha') for item in sources if item.get('sha')}, golden


def _test_images(ctx: ToolContext, version: dict, args: InferenceArgs) -> tuple[list[str], int, int]:
    """Resolved image ids, how many images of the chosen set were skipped and how many of those lost their file."""
    api = ctx.api
    pid = ctx.require_project()
    lookup = {image['id']: image for image in api.list_images(pid)}
    used_ids, used_hashes, golden = _sources(pid, version)
    folder = api.ROOT / pid

    def used(identifier):
        return identifier in used_ids or lookup[identifier]['sha'] in used_hashes or identifier == golden

    def lost(identifier):
        # The run re-hashes every source; a missing file would fail the whole batch.
        return not (folder / f'{identifier}.png').is_file()

    if args.images is not None:
        ids = ctx.resolve_many('image', args.images)
        removed = [value for value, identifier in zip(args.images, ids) if identifier not in lookup]
        if removed:
            raise ToolError(f'{"、".join(removed[:6])} 已從專案移除，不能檢測。', hint='請改用其他圖片。')
        overlap = [value for value, identifier in zip(args.images, ids) if used(identifier)]
        if overlap:
            raise ToolError(f'{"、".join(overlap[:6])} 是這個版本的訓練、校準或定位圖片，不能當測試圖片。',
                            hint='請移除它們，或改用 set 自動排除。')
        missing = [value for value, identifier in zip(args.images, ids) if lost(identifier)]
        if missing:
            raise ToolError(f'{"、".join(missing[:6])} 的圖片檔已遺失，不能檢測。',
                            hint='請移除它們再試；context.diagnose 會列出所有遺失的圖片。')
        return ids, 0, 0
    if args.set == 'all':
        candidates = list(lookup)
    else:
        members, selected = image_membership(api.load_project(pid), version.get('method'))[args.set]
        chosen = selected or members
        candidates = [identifier for identifier in lookup if identifier in chosen]
    unused = [identifier for identifier in candidates if not used(identifier)]
    present = [identifier for identifier in unused if not lost(identifier)]
    if not present:
        detail = (f'可用的 {len(unused)} 張圖片檔都已遺失' if unused
                  else f'{len(candidates)} 張都用於這個版本的訓練或校準' if candidates else '集合是空的')
        raise ToolError(f'{split_label(args.set)}集合沒有可用的測試圖片（{detail}）。',
                        hint='請改用 images 指定，或交棒 images.upload（split=test）上傳新圖片。')
    ids = present[:MAX_IMAGES]
    return ids, len(candidates) - len(ids), len(unused) - len(present)


def _run_refused(pid: str, version: dict, exc: ValueError) -> ToolError:
    """Point at the version only when the version itself cannot run (checked on this error path only)."""
    try:
        valid = lifecycle.version_valid(pid, version)[0]
    except (KeyError, TypeError):
        valid = False
    return ToolError(f'無法開始檢測：{clean_error(exc)}。',
                     hint=('這個版本目前不可用；用 context.versions 查看可用版本。' if not valid
                           else '版本本身可用；若是測試圖片遺失或變更，可用 context.diagnose 找出這些圖片後改選。'))


@tool('inference.run', title='圖片檢測', domain='compute', risk='R2', executor='server', args=InferenceArgs,
      description='用已保存的檢測版本檢測圖片（只建立工作紀錄）；images 與 set 擇一，set 自動排除訓練／校準圖片。',
      describe=lambda args: f'用 {args.version} 檢測' + (f' {len(args.images)} 張圖片' if args.images
                                                          else f'{split_label(args.set)}圖片'))
def inference_run(ctx: ToolContext, args: InferenceArgs):
    pid = ctx.require_project()
    version_id = ctx.resolve('version', args.version)
    version = lifecycle.record('versions', pid, version_id)
    if version.get('deleted_at'):
        raise ToolError(f'{args.version} 已刪除，不能用來檢測。', hint='用 context.versions 選擇可用版本。')
    require_idle(ctx)
    ids, skipped, missing = _test_images(ctx, version, args)
    try:
        # Validates sources, leakage and the frozen recipe under the workstation lock.
        job = lifecycle.start_version_run(pid, version_id, ids)
    except HTTPException as exc:
        raise _start_failed(ctx, exc) from exc
    except ValueError as exc:
        raise _run_refused(pid, version, exc) from exc
    ctx.work().append({'kind': 'job', 'id': job['id']})
    data = {'job': ref(ctx, 'job', job['id']), 'total': len(ids)}
    if skipped:
        data['skipped'] = skipped
    if missing:
        data['missing_files'] = missing
    # The page follows the job on the inspection flow; nested ui values are never chips or model input.
    return ToolResult(summary=f'開始用 {args.version} 檢測 {len(ids)} 張圖片', data=data,
                      ui={'follow': {'kind': 'job', 'id': job['id']}})


# ---------------------------------------------------------------------------
# Saved-application video tests and previews

class VideoArgs(Args):
    pipeline: str
    video: str


@tool('realtime.test_video', title='影片測試', domain='realtime', risk='R2', executor='server', args=VideoArgs,
      description='用已保存的應用流程逐格測試影片（建立影片工作 s#）。',
      describe=lambda args: f'用 {args.pipeline} 測試影片 {args.video}')
def test_video(ctx: ToolContext, args: VideoArgs):
    pid = ctx.require_project()
    pipeline_id = ctx.resolve('pipeline', args.pipeline)
    video_id = ctx.resolve('video', args.video)
    require_idle(ctx)
    request = realtime.StartRequest(pipeline_id=pipeline_id, source=realtime.Source(kind='video', video_id=video_id))
    try:
        session = realtime.start_session_work(pid, request)
    except HTTPException as exc:
        raise _start_failed(ctx, exc) from exc
    ctx.work().append({'kind': 'session', 'id': session['id']})
    # Like a job: the page shows the session on the video page while you follow the run.
    return ToolResult(summary=f'開始用 {args.pipeline} 測試影片 {args.video}',
                      data={'session': ref(ctx, 'session', session['id'])},
                      ui={'follow': {'kind': 'session', 'id': session['id']}})


class SessionArgs(Args):
    session: str


@tool('realtime.stop', title='停止影片測試', domain='realtime', risk='R2', executor='server', args=SessionArgs,
      description='停止這次任務用 realtime.test_video 啟動的影片測試（已處理的結果保留）；不能停止即時相機檢測。',
      describe=lambda args: f'停止 {args.session}')
def stop(ctx: ToolContext, args: SessionArgs):
    session_id = ctx.resolve('session', args.session)
    alias = ref(ctx, 'session', session_id) or args.session
    before = realtime._get(session_id)
    if before.get('status') not in ACTIVE_SESSION:
        return ToolResult(summary=f'{alias} 已經結束（{SESSION_STATUS.get(before.get("status"), "")}）',
                          data={'session': alias, 'status': before.get('status'),
                                'frames': before.get('processed_frames') or 0})
    # Camera inspections and sessions you started yourself are stopped only by you.
    if not any(item.get('id') == session_id for item in ctx.work()):
        raise ToolError(f'{alias} 不是這次任務啟動的影片測試，J.A.R.V.I.S. 不能停止它；要停止即時檢測，請你在即時檢測頁按「停止」。',
                        hint='realtime.stop 只能停止這次任務用 realtime.test_video 啟動的 s#；'
                             '可用 jobs.status 查看它目前的影格與指標。')
    session = realtime.stop_session(session_id)
    return ToolResult(summary=f'已要求停止 {alias}',
                      data={'session': alias, 'status': session.get('status'),
                            'frames': session.get('processed_frames') or 0})


class PreviewArgs(Args):
    pipeline: str
    image: str


def preview_facts(payload: dict, labels: dict) -> dict:
    objects = [item for item in payload.get('objects') or [] if isinstance(item, dict)]
    data = {'objects': len(objects)}
    for key, values in (
            ('labels', [item.get('label') for item in objects]),
            ('classes', [(item.get('classification') or {}).get('label') for item in objects]),
            ('decisions', [item.get('decision_label') or item.get('route') for item in objects])):
        counts = Counter(short(value, 16) for value in values if value)
        if counts:
            data[key] = dict(counts.most_common(5))
    metrics = metric_facts(payload.get('metrics'), labels)
    if metrics:
        data['metrics'] = metrics
    if payload.get('events'):
        data['events'] = len(payload['events'])
    timings = payload.get('node_timings_ms') or {}
    if timings:
        data['ms'] = num(float(sum(value for value in timings.values() if isinstance(value, (int, float)))), 3)
    return data


@tool('pipeline.preview', title='應用試跑', domain='pipeline', risk='R2', executor='server', args=PreviewArgs,
      description='用一張圖片試跑已保存的應用流程，回報物件、判定與節點指標。',
      describe=lambda args: f'用 {args.image} 試跑應用 {args.pipeline}')
def preview(ctx: ToolContext, args: PreviewArgs):
    pid = ctx.require_project()
    pipeline_id = ctx.resolve('pipeline', args.pipeline)
    image_id = ctx.resolve('image', args.image)
    require_idle(ctx)
    try:
        payload = pipelines.preview_pipeline(pid, pipeline_id, pipelines.PreviewRequest(image_id=image_id))
    except HTTPException as exc:
        raise _start_failed(ctx, exc) from exc
    except ToolError:
        raise
    except Exception as exc:  # Model loading/runtime failures are reported, never crash the run.
        raise ToolError(f'應用試跑失敗：{clean_error(exc)}') from exc
    data = preview_facts(payload, node_labels(pid, pipeline_id))
    summary = f'{args.pipeline} 在 {args.image} 偵測到 {data["objects"]} 個物件'
    if data.get('decisions'):
        summary += '：' + '、'.join(f'{key} {value}' for key, value in data['decisions'].items())
    return ToolResult(summary=summary, data=data)


# ---------------------------------------------------------------------------
# Waiting and cancelling

class WaitArgs(Args):
    job: str = Field(description='j# 或 s#')
    timeout_s: int = Field(default=1200, ge=30, le=3600)


@tool('jobs.wait', title='等待工作', domain='compute', risk='R0', executor='pause', args=WaitArgs,
      description='等待工作完成（期間不呼叫模型）並回傳結果摘要。',
      describe=lambda args: f'等待 {args.job} 完成')
def wait(ctx: ToolContext, args: WaitArgs):
    work_kind, identifier = resolve_work(ctx, args.job)
    if work_kind == 'session':
        session = realtime._get(identifier)
        if (session.get('source') or {}).get('kind') == 'camera' and session.get('status') in ('starting', 'running'):
            raise ToolError('即時相機檢測不會自行結束，不能等它完成。',
                            hint='不要用 jobs.wait 等即時相機檢測；可用 jobs.status 查看目前影格與指標，'
                                 '停止它要請對方在即時檢測頁操作。')
        label = '影片測試'
    else:
        job = ctx.api.get_job(identifier)
        label = job_label(job.get('kind'), job.get('split'))
    return {'kind': 'job', 'work_kind': work_kind, 'id': identifier,
            'ref': ref(ctx, work_kind, identifier) or args.job, 'label': label,
            'deadline': time.time() + args.timeout_s}


class CancelArgs(Args):
    job: str = Field(description='j# 或 s#')


@tool('jobs.cancel', title='取消工作', domain='compute', risk='R2', executor='server', args=CancelArgs,
      description='取消這次任務自己啟動的工作。',
      describe=lambda args: f'取消 {args.job}')
def cancel(ctx: ToolContext, args: CancelArgs):
    work_kind, identifier = resolve_work(ctx, args.job)
    alias = ref(ctx, work_kind, identifier) or args.job
    if not any(item.get('id') == identifier for item in ctx.work()):
        raise ToolError(f'{alias} 不是這次任務啟動的工作，J.A.R.V.I.S. 不能取消它；要取消請你在「工作進度」按取消。',
                        hint='jobs.cancel 只能取消這次任務自己啟動的 j#／s#。')
    if work_kind == 'session':
        session = realtime.stop_session(identifier)
        return ToolResult(summary=f'已停止 {alias}', data={'job': alias, 'status': session.get('status')})
    job = lifecycle.cancel(identifier)
    if job.get('status') not in ACTIVE_JOB:
        return ToolResult(summary=f'{alias} 已經結束', data={'job': alias, 'status': job.get('status')})
    return ToolResult(summary=f'已要求取消 {alias}', data={'job': alias, 'status': 'cancelling'})


# ---------------------------------------------------------------------------
# Polled by backend/agent_runs.py while jobs.wait is pending

def work_state(ctx: ToolContext, work_kind: str, identifier: str) -> dict:
    if work_kind == 'session':
        session = realtime._get(identifier)
        status = session.get('status')
        return {'terminal': status not in ACTIVE_SESSION, 'status': status,
                'progress': session.get('processed_frames') or 0, 'total': None,
                'stage': SESSION_STATUS.get(status, status)}
    job = ctx.api.get_job(identifier)
    status = job.get('status')
    active = status in ACTIVE_JOB
    stage = ('正在取消' if job.get('cancel_requested') else STAGE_NAMES.get(job.get('stage'), '執行中')) if active else None
    total = job.get('total')
    return {'terminal': not active, 'status': status, 'progress': job.get('progress') or 0,
            'total': total if isinstance(total, int) and total > 0 else None, 'stage': stage}


def wait_summary(ctx: ToolContext, work_kind: str, identifier: str) -> dict:
    """Compact final facts of finished work for the model."""
    if work_kind == 'session':
        return session_facts(ctx, realtime._get(identifier))
    job = ctx.api.get_job(identifier)
    if job.get('kind') == 'training':
        return training_facts(ctx, job)
    if job.get('status') != 'completed' or job.get('split') == 'preview':
        return status_facts(ctx, job)
    try:
        # Cached: results.analyze right after this wait reuses the same evaluation.
        context = result_context(ctx, job)
    except (HTTPException, ValueError, OSError, RuntimeError):
        context = None
    return job_result_facts(ctx, job, context, brief=True)
