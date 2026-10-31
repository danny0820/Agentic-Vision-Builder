"""Read-only interpretation of finished work: analysis, result images, status and rule trials.

Facts are computed by the backend from stored results (decisions, score or
confidence distributions, misjudged examples) so the model reasons over a
few hundred tokens instead of raw job records.
"""
from collections import Counter
import math
from pathlib import Path
import re
import threading
import time
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import Field, ValidationError

from .. import agent_results, lifecycle, pipelines, realtime
from .digest import (ACTIVE_JOB, ACTIVE_SESSION, JOB_STATUS, SESSION_STATUS, STAGE_NAMES, ago, clean_error,
                     field_errors, job_label, num, ref, rule_facts, short)
from .images import compact_jpeg
from .registry import Args, ToolContext, ToolError, ToolResult, tool


WORK_REF = re.compile(r'^([js])\d{1,6}$')
VIEW_NAMES = {'overlay': '疊圖', 'heat': '熱圖', 'crop': '檢查區域', 'original': '原圖'}
DECISION_NAMES = {'ok': 'OK', 'ng': 'NG', 'unknown': '無法判定', 'unscored': '未判定', 'failed': '失敗'}
# agent_results counts → decision keys, used when the job was re-evaluated with its own rules.
COUNT_KEYS = (('predicted_normal', 'ok'), ('predicted_defect', 'ng'), ('unknown', 'unknown'),
              ('unscored', 'unscored'), ('failed', 'failed'))
# Metrics a rule trial reports next to the decision counts.
TRIAL_METRICS = ('accuracy', 'fp', 'fn', 'evaluated', 'classification', 'detection')
# Evaluations re-hash sources and models, so they are cached per job revision.
_EVALUATIONS: dict[tuple, dict] = {}
_CONTEXTS: dict[tuple, tuple[float, object]] = {}
_EVALUATIONS_LOCK = threading.Lock()
CONTEXT_TTL = 300


def resolve_work(ctx: ToolContext, value: str) -> tuple[str, str]:
    """('job' | 'session', real id) for a j# (image work) or s# (video work) reference."""
    text = (value or '').strip()
    match = WORK_REF.match(text)
    if match:
        kind = 'job' if match[1] == 'j' else 'session'
        return kind, ctx.resolve(kind, text)
    for kind in ('job', 'session'):
        try:
            return kind, ctx.resolve(kind, text)
        except ToolError:
            continue
    raise ToolError(f'找不到工作「{short(text, 20)}」。', hint='圖片工作用 j#、影片工作用 s#；最近的工作見專案狀態或 context.refresh。')


def result_context(ctx: ToolContext, job: dict):
    """agent_results.collect_result_context of a finished job, reused while the job is unchanged."""
    key = (job['id'], job.get('updated_at'))
    with _EVALUATIONS_LOCK:
        cached = _CONTEXTS.get(key)
    if cached is not None and time.time() - cached[0] < CONTEXT_TTL:
        return cached[1]
    context = agent_results.collect_result_context(ctx.api, agent_results.ResultSource(
        project_id=job['project_id'], kind='job', resource_id=job['id']))
    with _EVALUATIONS_LOCK:
        if len(_CONTEXTS) >= 16:
            _CONTEXTS.pop(next(iter(_CONTEXTS)))
        _CONTEXTS[key] = (time.time(), context)
    return context


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _quantiles(values) -> dict | None:
    ordered = sorted(value for value in values if _finite(value))
    if not ordered:
        return None

    def at(fraction):
        return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]
    return {'min': num(ordered[0]), 'p50': num(at(.5)), 'p90': num(at(.9)), 'max': num(ordered[-1])}


def _decisions(rows) -> dict:
    counts = Counter('failed' if row.get('error') else str(row.get('decision') or 'UNKNOWN').lower() for row in rows)
    return dict(counts.most_common())


def decision_text(decisions: dict, limit: int = 4) -> str:
    # Rule trials carry their metrics in the same dict; only decision counts are named here.
    counts = [(key, value) for key, value in decisions.items() if key not in TRIAL_METRICS]
    return '、'.join(f'{DECISION_NAMES.get(key, key)} {value}' for key, value in counts[:limit])


def _score(row):
    return row.get('image_score', row.get('max_score'))


def row_facts(ctx: ToolContext, row: dict, method: str | None) -> dict:
    """One stored result row as compact facts."""
    out = {'img': ref(ctx, 'image', row.get('image_id')) or '已移除', 'name': short(row.get('name'), 32)}
    if row.get('error'):
        out['error'] = clean_error(row['error'], 60)
        return out
    out['decision'] = row.get('decision')
    if method in ('patchcore', 'pixel_compare'):
        if _finite(_score(row)):
            out['score'] = num(_score(row))
        if row.get('regions'):
            out['regions'] = len(row['regions'])
    elif method == 'classifier':
        if row.get('predicted_class'):
            out['class'] = short(row['predicted_class'], 20)
        if _finite(row.get('confidence')):
            out['conf'] = num(row['confidence'], 3)
    elif method == 'detector':
        detections = [item for item in row.get('detections') or [] if isinstance(item, dict)]
        out['objects'] = len(detections)
        labels = Counter(short(item.get('name'), 16) for item in detections)
        if labels:
            out['labels'] = dict(labels.most_common(4))
    if row.get('actual') in ('OK', 'NG'):
        out['actual'] = row['actual']
    if row.get('actual_class'):
        out['actual_class'] = short(row['actual_class'], 20)
    return out


def distribution(ctx: ToolContext, rows: list, method: str | None) -> dict:
    """Score / class / object distributions that ground threshold and error analysis."""
    usable = [row for row in rows if not row.get('error')]
    out = {}
    if method in ('patchcore', 'pixel_compare'):
        scored = [(_score(row), row) for row in usable if _finite(_score(row))]
        quantiles = _quantiles(value for value, _ in scored)
        if quantiles:
            out['scores'] = quantiles
            out['highest'] = [{'img': ref(ctx, 'image', row.get('image_id')) or '已移除',
                               'name': short(row.get('name'), 28), 'score': num(value)}
                              for value, row in sorted(scored, key=lambda item: -item[0])[:3]]
    elif method == 'classifier':
        classes = Counter(short(row['predicted_class'], 20) for row in usable if row.get('predicted_class'))
        if classes:
            out['classes'] = dict(classes.most_common(6))
        low = sum(row.get('confidence_passed') is False for row in usable)
        if low:
            out['low_confidence'] = low
        quantiles = _quantiles(row.get('confidence') for row in usable)
        if quantiles:
            out['confidence'] = quantiles
    elif method == 'detector':
        labels, confidences, empty = Counter(), [], 0
        for row in usable:
            detections = [item for item in row.get('detections') or [] if isinstance(item, dict)]
            empty += not detections
            for item in detections:
                labels[short(item.get('name'), 16)] += 1
                confidences.append(item.get('confidence'))
        if labels:
            out['objects'] = dict(labels.most_common(6))
        if empty:
            out['images_without_objects'] = empty
        quantiles = _quantiles(confidences)
        if quantiles:
            out['confidence'] = quantiles
    return out


def _quality(metrics: dict) -> dict:
    out = {}
    for key, name in (('accuracy', 'accuracy'), ('precision', 'precision'), ('recall', 'recall'),
                      ('false_positive_rate', 'fpr'), ('false_negative_rate', 'fnr'), ('image_auroc', 'auroc'),
                      ('coverage', 'coverage')):
        if _finite(metrics.get(key)):
            out[name] = num(metrics[key])
    if metrics.get('evaluated'):
        confusion = metrics.get('confusion') or {}
        out.update(evaluated=metrics['evaluated'], fp=confusion.get('false_positive', 0),
                   fn=confusion.get('false_negative', 0))
    classification = metrics.get('classification')
    if isinstance(classification, dict) and classification.get('evaluated'):
        item = {key: num(classification[key]) for key in ('accuracy', 'coverage', 'evaluated')
                if _finite(classification.get(key))}
        recalls = sorted((value['recall'], name) for name, value in (classification.get('per_class') or {}).items()
                         if isinstance(value, dict) and _finite(value.get('recall')))
        if recalls:
            item['lowest_recall'] = {short(name, 20): num(value) for value, name in recalls[:3]}
        out['classification'] = item
    detection = metrics.get('detection')
    if isinstance(detection, dict) and detection.get('evaluated_images'):
        out['detection'] = {key: num(detection[key]) for key in (
            'precision', 'recall', 'map50', 'map50_95', 'false_positive', 'false_negative', 'evaluated_images')
            if _finite(detection.get(key))}
    return out


def current_rules(ctx: ToolContext, job: dict) -> tuple:
    """(rules a finished job is judged by now or None, whether they differ from its stored rules).

    Stored rules are the version's or the training-time snapshot's, which is
    what collect_result_context evaluates with. A calibration job is judged by
    the calibration you saved for its model instead, as the training panel does.
    """
    try:
        stored = agent_results._rules(job)
    except (HTTPException, ValueError, KeyError, TypeError):
        stored = None
    if job.get('kind') != 'calibration':
        return stored, False
    saved = (job.get('calibration') or {}).get('rules')
    if not saved:
        try:
            calibration = ctx.api.load_project(job['project_id']).calibrations.get(job.get('method')) or {}
        except HTTPException:
            calibration = {}
        if job.get('artifact_id') and calibration.get('artifact_id') == job['artifact_id']:
            saved = calibration.get('rules')
    if not saved:
        return stored, False
    try:
        rules = lifecycle.Rules.model_validate(saved)
    except ValidationError:
        return stored, False
    return rules, stored is None or rules.model_dump() != stored.model_dump()


def training_facts(ctx: ToolContext, job: dict) -> dict:
    data = {'job': ref(ctx, 'job', job['id']), 'kind': '訓練', 'method': job.get('method'),
            'status': job.get('status')}
    artifact = ref(ctx, 'artifact', job.get('artifact_id'))
    if artifact:
        data['artifact'] = artifact
    if job.get('status') in ACTIVE_JOB and job.get('total'):
        data['progress'] = f'{job.get("progress") or 0}/{job["total"]}'
    metrics = {}
    for key, value in (job.get('metrics') or {}).items():
        name = str(key).replace('metrics/', '')
        if _finite(value) and 'loss' not in name and len(metrics) < 6:
            metrics[name[:28]] = num(value)
    if metrics:
        data['metrics'] = metrics
    config = job.get('config') or {}
    settings = {key: num(config[key]) for key in ('size', 'epochs', 'batch') if _finite(config.get(key))}
    if settings:
        data['config'] = settings
    if job.get('error'):
        data['error'] = clean_error(job['error'], 120)
    return data


def job_result_facts(ctx: ToolContext, job: dict, context=None, *, brief: bool = False) -> dict:
    """Compact facts of an image job, optionally enriched by agent_results."""
    method = job.get('method')
    rows = job.get('results') or []
    data = {'job': ref(ctx, 'job', job['id']), 'kind': job_label(job.get('kind'), job.get('split')),
            'method': method, 'status': job.get('status'), 'processed': len(rows)}
    version = ref(ctx, 'version', job.get('version_id'))
    if version:
        data['version'] = version
    rules, changed = current_rules(ctx, job)
    facts = rule_facts(method, rules.model_dump()) if rules is not None else {}
    if facts:
        data['rules'] = facts
    judged = None
    if changed and job.get('status') == 'completed':
        # A saved calibration replaces the rules the stored context was judged by.
        try:
            judged = _judged(job, rules)
        except (ToolError, HTTPException, ValueError):
            judged = None
    counts = getattr(context, 'counts', None) or {}
    if judged is not None:
        data['decisions'] = judged['decisions']
    elif 'predicted_normal' in counts:
        # Re-evaluated with the job's own rules; stored calibration rows are UNSCORED.
        data['decisions'] = {name: counts[key] for key, name in COUNT_KEYS if counts.get(key)}
    else:
        data['decisions'] = _decisions(rows)
    data.update(distribution(ctx, rows, method))
    if job.get('error'):
        data['error'] = clean_error(job['error'], 120)
    quality, examples = {}, []
    if judged is not None:
        quality, examples = judged['quality'], [row_facts(ctx, row, method) for row in judged['examples']]
    elif context is not None:
        by_id = {row.get('image_id'): row for row in rows}
        quality = _quality(context.metrics)
        examples = [row_facts(ctx, by_id[iid], method) for iid in context.example_result_ids if iid in by_id]
    if quality:
        data['metrics'] = quality
    if examples:
        data['examples'] = examples[:3 if brief else 5]
    if context is not None:
        limits = [short(text, 60) for text in context.limitations]
        data['limitations'] = limits[:2] if brief else limits[:4]
    return data


def _compact_value(value, depth: int = 0):
    if isinstance(value, dict):
        if depth >= 2:
            return f'{len(value)} 項'
        return {short(key, 20): _compact_value(item, depth + 1) for key, item in list(value.items())[:8]}
    if isinstance(value, list):
        return f'{len(value)} 項'
    if isinstance(value, float):
        return num(value)
    if isinstance(value, str):
        return short(value, 30)
    return value


def node_labels(project_id: str, pipeline_id) -> dict:
    try:
        flow = pipelines.get_pipeline(project_id, pipeline_id)
    except (HTTPException, KeyError, TypeError, ValueError):
        return {}
    labels = {}
    for node in flow.get('nodes', []):
        data = node.get('data') or {}
        snapshot = data.get('definition_snapshot') or {}
        labels[node.get('id')] = data.get('label') or snapshot.get('name') or data.get('kind')
    return labels


def metric_facts(metrics, labels: dict) -> dict:
    """Custom-node metrics (counts, totals) keyed by readable node labels."""
    if not isinstance(metrics, dict):
        return {}
    return {short(labels.get(node_id) or node_id, 20): _compact_value(values)
            for node_id, values in list(metrics.items())[:4] if values}


def session_facts(ctx: ToolContext, session: dict) -> dict:
    data = {'session': ref(ctx, 'session', session['id']), 'status': session.get('status'),
            'frames': session.get('processed_frames') or 0}
    pipeline = ref(ctx, 'pipeline', session.get('pipeline_id'))
    if pipeline:
        data['pipeline'] = pipeline
    source = session.get('source') or {}
    if source.get('kind') == 'video':
        data['video'] = ref(ctx, 'video', source.get('video_id')) or '已移除'
    else:
        data['camera'] = source.get('index', 0)
    if session.get('dropped_frames'):
        data['dropped'] = session['dropped_frames']
    last = session.get('last_result') or {}
    # Processing time and the video position reached are different numbers.
    if _finite(session.get('started_at')):
        data['run_seconds'] = round((session.get('finished_at') or time.time()) - session['started_at'], 1)
    position = (last.get('frame') or {}).get('timestamp')
    if source.get('kind') == 'video' and _finite(position):
        data['video_seconds'] = round(position, 1)
    metrics = metric_facts(last.get('metrics'), node_labels(session['project_id'], session.get('pipeline_id')))
    if metrics:
        data['metrics'] = metrics
    objects = [item for item in last.get('objects') or [] if isinstance(item, dict)]
    if objects:
        labels = Counter(short(item.get('decision_label') or (item.get('classification') or {}).get('label')
                               or item.get('label'), 16) for item in objects)
        data['last_frame'] = {'objects': len(objects), 'labels': dict(labels.most_common(4))}
    events = len(session.get('event_history') or []) + int(session.get('events_omitted') or 0)
    if events:
        data['events'] = events
    if session.get('error'):
        data['error'] = clean_error(session['error'], 120)
    return data


def status_facts(ctx: ToolContext, job: dict) -> dict:
    status = job.get('status')
    data = {'job': ref(ctx, 'job', job['id']), 'kind': job_label(job.get('kind'), job.get('split')),
            'status': status}
    if job.get('total'):
        data['progress'] = f'{job.get("progress") or 0}/{job["total"]}'
    if status in ACTIVE_JOB:
        data['stage'] = '正在取消' if job.get('cancel_requested') else STAGE_NAMES.get(job.get('stage'), '執行中')
    for key, kind in (('version_id', 'version'), ('artifact_id', 'artifact')):
        alias = ref(ctx, kind, job.get(key))
        if alias:
            data[kind] = alias
    if job.get('error'):
        data['error'] = clean_error(job['error'], 120)
    data['created'] = ago(job.get('created'))
    return data


class WorkArgs(Args):
    job: str = Field(description='j# 或 s#')


def _not_finished(alias: str, job: dict) -> ToolError:
    status = job.get('status')
    if status in ACTIVE_JOB:
        progress = f'（{job.get("progress") or 0}/{job["total"]}）' if job.get('total') else ''
        return ToolError(f'{alias} 還在{JOB_STATUS.get(status, status)}{progress}，完成後才有結果。',
                         hint=f'先用 jobs.wait 等 {alias} 完成。')
    return ToolError(f'{alias} {JOB_STATUS.get(status, status)}'
                     + (f'：{clean_error(job.get("error"), 80)}' if job.get('error') else '')
                     + '，沒有完整結果。')


def _session_running(ctx: ToolContext, alias: str, session: dict) -> ToolError:
    """Only work this run started may be stopped by the model; a camera session never ends on its own."""
    if any(item.get('id') == session['id'] for item in ctx.work()):
        return ToolError(f'{alias} 還在執行，結束後才能分析。',
                         hint=f'用 jobs.wait 等 {alias} 結束，或用 realtime.stop 停止後再分析。')
    if (session.get('source') or {}).get('kind') == 'camera':
        return ToolError(f'{alias} 是執行中的即時相機檢測，不會自行結束；停止前只能查看目前的影格與指標，'
                         '要停止請你在即時檢測頁按「停止」。',
                         hint='不要用 jobs.wait 等它，也不能停止它；可用 jobs.status 查看目前的影格與指標。')
    return ToolError(f'{alias} 還在執行，結束後才能分析；要提早停止請你在即時檢測頁按「停止」。',
                     hint=f'可用 jobs.wait 等 {alias} 結束，或用 jobs.status 查看目前的影格與指標；'
                          '它不是這次任務啟動的，不能用 realtime.stop 停止。')


@tool('results.analyze', title='分析結果', domain='results', risk='R0', executor='server', args=WorkArgs,
      description='分析完成的工作：判定統計、分數／信心分布、可疑例子、指標與限制。',
      describe=lambda args: f'分析 {args.job} 的結果')
def analyze(ctx: ToolContext, args: WorkArgs):
    pid = ctx.require_project()
    work_kind, identifier = resolve_work(ctx, args.job)
    alias = ref(ctx, work_kind, identifier) or args.job
    if work_kind == 'session':
        session = realtime._get(identifier)
        if session.get('status') in ACTIVE_SESSION:
            raise _session_running(ctx, alias, session)
        data = session_facts(ctx, session)
        try:
            context = agent_results.collect_result_context(ctx.api, agent_results.ResultSource(
                project_id=pid, kind='session', resource_id=identifier))
            data['limitations'] = [short(text, 60) for text in context.limitations[:3]]
        except HTTPException:
            pass
        return ToolResult(summary=f'{alias} 處理 {data["frames"]} 影格', data=data)
    job = ctx.api.get_job(identifier)
    if job.get('kind') == 'training':
        data = training_facts(ctx, job)
        summary = (f'{alias} {JOB_STATUS.get(job.get("status"), "")}'
                   + (f'，產生 {data["artifact"]}' if data.get('artifact') else ''))
        return ToolResult(summary=summary, data=data)
    if job.get('status') != 'completed':
        raise _not_finished(alias, job)
    try:
        context = result_context(ctx, job)
    except HTTPException as exc:
        raise ToolError(clean_error(exc)) from exc
    data = job_result_facts(ctx, job, context)
    return ToolResult(summary=f'{alias}：{decision_text(data["decisions"]) or "沒有結果"}', data=data)


class ViewImageArgs(Args):
    job: str
    image: str
    view: Literal['overlay', 'heat', 'crop', 'original'] = 'overlay'


@tool('results.view_image', title='查看結果圖', domain='results', risk='R0', executor='server', args=ViewImageArgs,
      description='查看一張結果圖（需你允許看圖）；heat 僅 PatchCore。',
      describe=lambda args: f'查看 {args.job} 中 {args.image} 的{VIEW_NAMES[args.view]}')
def view_image(ctx: ToolContext, args: ViewImageArgs):
    if not ctx.allow_images:
        raise ToolError('你尚未允許 J.A.R.V.I.S. 查看圖片；可在輸入框旁開啟「允許查看圖片」。',
                        hint='改用 results.analyze 的數據判斷，需要看圖時請對方開啟「允許查看圖片」。')
    work_kind, job_id = resolve_work(ctx, args.job)
    if work_kind != 'job':
        raise ToolError('影片工作沒有可查看的結果圖。', hint='請指定圖片工作 j#。')
    image_id = ctx.resolve('image', args.image)
    job = ctx.api.get_job(job_id)
    row = next((item for item in job.get('results') or [] if item.get('image_id') == image_id), None)
    if row is None:
        raise ToolError(f'{args.job} 沒有 {args.image} 的結果。', hint='可先用 results.analyze 找出要看的圖片。')
    if args.view == 'heat' and job.get('method') != 'patchcore':
        raise ToolError('只有 PatchCore 工作有熱圖。', hint='請改用 view=overlay、crop 或 original。')
    try:
        if args.view == 'original':
            source = ctx.api.ROOT / job['project_id'] / f'{image_id}.png'
            if not source.is_file():
                raise ToolError('原始圖片檔已移除，無法查看。')
        else:
            if row.get('error'):
                raise ToolError(f'{args.image} 執行失敗，沒有{VIEW_NAMES[args.view]}。', hint='可改看 view=original。')
            response = lifecycle.output_image(job_id, image_id, args.view)
            source = Path(response.path) if isinstance(response, FileResponse) else bytes(response.body)
        payload = compact_jpeg(source)
    except HTTPException as exc:
        raise ToolError(clean_error(exc)) from exc
    except (OSError, ValueError) as exc:
        raise ToolError(f'無法讀取這張結果圖：{clean_error(exc)}') from exc
    facts = row_facts(ctx, row, job.get('method'))
    name = f'{args.job}-{args.image}-{args.view}.jpg'
    parts = [facts['decision']] if facts.get('decision') else []
    if facts.get('score') is not None:
        parts.append(f'分數 {facts["score"]}')
    if facts.get('class') and facts['class'] != facts.get('decision'):
        parts.append(f'類別 {facts["class"]}')
    if facts.get('objects') is not None:
        parts.append(f'{facts["objects"]} 個物件')
    detail = '、'.join(parts)
    return ToolResult(summary=f'已查看 {args.image} 的{VIEW_NAMES[args.view]}' + (f'（{detail}）' if detail else ''),
                      data={**facts, 'view': args.view},
                      image={'mime_type': payload['mime_type'], 'data': payload['data'], 'name': name})


@tool('jobs.status', title='工作狀態', domain='compute', risk='R0', executor='server', args=WorkArgs,
      description='查看工作狀態與進度（不等待）。',
      describe=lambda args: f'查看 {args.job} 的進度')
def status(ctx: ToolContext, args: WorkArgs):
    work_kind, identifier = resolve_work(ctx, args.job)
    if work_kind == 'session':
        data = session_facts(ctx, realtime._get(identifier))
        return ToolResult(summary=f'{data["session"]} {SESSION_STATUS.get(data["status"], data["status"])}', data=data)
    data = status_facts(ctx, ctx.api.get_job(identifier))
    summary = f'{data["job"]} {JOB_STATUS.get(data["status"], data["status"])}' + (
        f' {data["progress"]}' if data.get('progress') and data['status'] in ACTIVE_JOB else '')
    return ToolResult(summary=summary, data=data)


class EvaluateArgs(Args):
    job: str
    threshold: float | None = Field(default=None, ge=0, description='PatchCore')
    pixel_threshold: float | None = Field(default=None, ge=0, description='PatchCore')
    min_area: int | None = Field(default=None, ge=1, description='PatchCore')
    confidence: float | None = Field(default=None, ge=0, le=1, description='分類／偵測')


RULE_FIELDS = ('threshold', 'pixel_threshold', 'min_area', 'confidence')
METHOD_FIELDS = {'patchcore': {'threshold', 'pixel_threshold', 'min_area'}, 'classifier': {'confidence'},
                 'detector': {'confidence'}}


def _judged(job: dict, rules) -> dict:
    """Decision counts, quality metrics and misjudged example rows of a finished job under `rules`."""
    key = (job['id'], job.get('updated_at'), rules.model_dump_json())
    with _EVALUATIONS_LOCK:
        cached = _EVALUATIONS.get(key)
    if cached is not None:
        return cached
    try:
        report = lifecycle.evaluated(job, rules)
    except (OSError, RuntimeError) as exc:
        raise ToolError(f'無法讀取工作的分數檔：{clean_error(exc)}') from exc
    rows = report.get('results') or []
    wanted = set(agent_results._error_examples(rows))
    result = {'decisions': _decisions(rows), 'quality': _quality(report.get('metrics') or {}),
              'examples': [row for row in rows if row.get('image_id') in wanted][:5]}
    with _EVALUATIONS_LOCK:
        if len(_EVALUATIONS) >= 32:
            _EVALUATIONS.pop(next(iter(_EVALUATIONS)))
        _EVALUATIONS[key] = result
    return result


def _evaluate(job: dict, rules) -> dict:
    judged = _judged(job, rules)
    return {**judged['decisions'],
            **{key: value for key, value in judged['quality'].items() if key in TRIAL_METRICS}}


def _diff(before: dict, after: dict) -> str:
    names = {**DECISION_NAMES, 'fp': '誤判', 'fn': '漏檢'}
    parts = []
    for key in ('ng', 'ok', 'unknown', 'fp', 'fn'):
        if before.get(key, 0) != after.get(key, 0):
            parts.append(f'{names[key]} {before.get(key, 0)}→{after.get(key, 0)}')
    return '、'.join(parts) or '判定結果不變'


@tool('calibration.evaluate', title='試算規則', domain='results', risk='R0', executor='server', args=EvaluateArgs,
      description='用新門檻／信心重算完成的校準或檢測工作，回報前後差異（不保存）。',
      describe=lambda args: f'試算 {args.job} 的判定規則' + ''.join(
          f'・{key} {num(getattr(args, key))}' for key in RULE_FIELDS if getattr(args, key) is not None))
def evaluate(ctx: ToolContext, args: EvaluateArgs):
    work_kind, job_id = resolve_work(ctx, args.job)
    if work_kind != 'job':
        raise ToolError('影片工作沒有可試算的判定規則。', hint='請指定圖片工作 j#。')
    alias = ref(ctx, 'job', job_id) or args.job
    job = ctx.api.get_job(job_id)
    if job.get('kind') not in ('calibration', 'inference') or job.get('split') == 'preview':
        raise ToolError('只有完成的校準或圖片檢測工作可以試算規則。',
                        hint='訓練完成後先交棒 calibration.run，再對校準工作 j# 試算。')
    if job.get('status') != 'completed':
        raise _not_finished(alias, job)
    method = job.get('method')
    patch = {key: getattr(args, key) for key in RULE_FIELDS if getattr(args, key) is not None}
    unused = set(patch) - METHOD_FIELDS.get(method, set(RULE_FIELDS))
    if unused:
        allowed = '、'.join(sorted(METHOD_FIELDS.get(method, ())))
        raise ToolError(f'{method} 不使用 {"、".join(sorted(unused))}；可試算：{allowed}。')
    # A calibration job is judged by the calibration you saved, as the training panel shows it.
    current, _ = current_rules(ctx, job)
    if current is None:
        raise ToolError('找不到這個工作使用的判定規則，無法試算。')
    if job.get('version_id') and any(getattr(current, key) != value for key, value in patch.items()):
        version = ref(ctx, 'version', job['version_id']) or '已發布版本'
        raise ToolError(f'{alias} 是用 {version} 檢測的工作，規則已隨版本固定，不能試算；'
                        '要調整規則請對校準工作試算，或在訓練流程重新校準後發布新版本。',
                        hint='改對校準工作 j# 使用 calibration.evaluate。')
    try:
        merged = lifecycle.Rules.model_validate({**current.model_dump(), **patch})
    except ValidationError as exc:
        raise field_errors(exc, '判定規則不正確') from exc
    before = _evaluate(job, current)
    after = _evaluate(job, merged) if patch else before
    data = {'job': alias, 'rules': rule_facts(method, merged.model_dump()), 'before': before, 'after': after}
    if method in ('patchcore', 'pixel_compare'):
        quantiles = _quantiles(_score(row) for row in job.get('results') or [] if not row.get('error'))
        if quantiles:
            data['scores'] = quantiles
    changes = '、'.join(f'{key} {num(getattr(current, key))}→{num(value)}' for key, value in patch.items()
                        if getattr(current, key) != value)
    summary = f'{changes}：{_diff(before, after)}' if changes else f'目前規則：{decision_text(before)}'
    return ToolResult(summary=summary, data=data)
