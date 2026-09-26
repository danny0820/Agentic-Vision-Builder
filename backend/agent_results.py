"""Traceable facts from finished inspection jobs, without changing their rules."""
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from . import lifecycle
from .agent_context import EvidenceRef, _records
from .contracts import Project


class ResultSource(BaseModel):
    model_config = ConfigDict(extra='forbid')
    project_id: str = Field(min_length=1, max_length=128)
    kind: Literal['job', 'session']
    resource_id: str = Field(min_length=1, max_length=128)


class ResultContext(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    source: ResultSource
    status: str
    processed: int
    failed: int | None
    label_coverage: dict[str, JsonValue]
    metrics: dict[str, JsonValue]
    counts: dict[str, JsonValue] = Field(default_factory=dict)
    example_result_ids: list[str] = Field(default_factory=list, max_length=5)
    evidence: list[EvidenceRef]
    limitations: list[str]
    summary: str


def _rules(job):
    if job.get('version_id'):
        version = lifecycle.record('versions', job['project_id'], job['version_id'])
        return lifecycle.Rules.model_validate(version['rules'])
    # Older jobs can lack a published version. Their captured workflow remains
    # the source of rules; never use the current editor or optimize on results.
    project = Project.model_validate(job['snapshot'])
    values = {field: getattr(project, field) for field in ('threshold', 'pixel_threshold', 'min_area')}
    for node in project.workflow.nodes:
        if node.data.kind in ('classification_decision', 'detection_decision', 'detection_filter'):
            values.update({field: getattr(node.data, field) for field in (
                'confidence', 'normal_classes', 'class_names', 'expected_count', 'decision_enabled')})
    return lifecycle.Rules.model_validate(values)


def _facts(source, status, processed, failed, coverage, metrics, counts, examples, limitations):
    evidence = []

    def add(field, value):
        evidence.append(EvidenceRef(id=f'result:{source.kind}:{source.resource_id}:{len(evidence) + 1}',
            kind='evaluation', resource_id=source.resource_id, field=field, value=value))

    for field, value in (('status', status), ('processed', processed), ('failed', failed),
                         ('label_coverage', coverage), ('counts', counts), ('metrics', metrics)):
        add(field, value)
    for field, value in metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            add(f'metrics.{field}', value)
    if examples:
        add('example_result_ids', examples)
    if source.kind == 'session':
        summary = f'執行階段已處理 {processed} 個影格。沒有影片真值，不能計算辨識或計數準確率。'
    else:
        summary = f'圖片工作共處理 {processed} 張，其中 {failed} 張執行失敗。'
        if metrics.get('accuracy') is not None:
            summary += f'品質判定準確率為 {metrics["accuracy"]:.1%}，評估 {metrics["evaluated"]} 張有品質標註且可判定的圖片。'
        elif isinstance(metrics.get('classification'), dict) and metrics['classification'].get('accuracy') is not None:
            classification = metrics['classification']
            summary += f'分類準確率為 {classification["accuracy"]:.1%}，評估 {classification["evaluated"]} 張可用分類標註。'
        else:
            summary += '目前沒有可用的品質／分類準確率。'
    return ResultContext(source=source, status=status, processed=processed, failed=failed,
        label_coverage=coverage, metrics=metrics, counts=counts, example_result_ids=examples,
        evidence=evidence, limitations=limitations, summary=summary)


def _error_examples(results):
    output = []
    for row in results:
        quality_error = row.get('actual') in ('OK', 'NG') and row.get('decision') in ('OK', 'NG') and row['actual'] != row['decision']
        classification_error = bool(row.get('actual_class')) and bool(row.get('predicted_class')) and row.get('confidence_passed') is not False and row['actual_class'] != row['predicted_class']
        if row.get('error') or quality_error or classification_error or row.get('decision') == 'UNKNOWN':
            identifier = row.get('image_id')
            if identifier and identifier not in output:
                output.append(identifier)
            if len(output) == 5:
                break
    return output


def collect_result_context(api, source: ResultSource) -> ResultContext:
    source = ResultSource.model_validate(source)
    api.load_project(source.project_id)
    if source.kind == 'session':
        row = next((value for value in _records(api, 'realtime_sessions', source.project_id)
                    if value['id'] == source.resource_id), None)
        if row is None:
            raise HTTPException(404, '找不到此專案的結果')
        if row['status'] not in ('completed', 'stopped', 'failed'):
            raise HTTPException(409, '請等待影片執行階段結束後解讀結果')
        counts = {field: row[field] for field in ('processed_frames', 'captured_frames', 'dropped_frames') if field in row}
        limitations = ['影片沒有品質、分類、偵測或計數真值；處理完成不代表辨識正確。',
                       '只提供處理數；捨棄影格不是辨識失敗，未記錄逐影格失敗數。']
        if row['status'] != 'completed':
            limitations.append('此執行階段未自然完成，處理數只涵蓋已處理部分。')
        return _facts(source, row['status'], int(row.get('processed_frames', 0)), None,
                      {'available': False}, {}, counts, [], limitations)
    job = api.get_job(source.resource_id)
    if job['project_id'] != source.project_id:
        raise HTTPException(404, '找不到此專案的結果')
    if job['status'] != 'completed':
        raise HTTPException(409, '請等待圖片批次完成後解讀結果')
    rows = job.get('results', [])
    failed = sum(bool(row.get('error')) or row.get('status') in ('failed', 'cancelled') or
                 row.get('decision') in ('ERROR', 'FAILED') for row in rows)
    coverage = {'total': len(rows), 'quality_labeled': sum(row.get('actual') in ('OK', 'NG') for row in rows),
                'classification_labeled': sum(bool(row.get('actual_class')) for row in rows),
                'detection_reviewed': sum(row.get('detection_reviewed') is True for row in rows)}
    coverage['quality_fraction'] = coverage['quality_labeled'] / len(rows) if rows else None
    limitations = []
    metrics, counts = {}, {'total': len(rows), 'failed': failed}
    evaluated_rows = rows
    try:
        # Avoid the legacy resource reader creating a missing project directory.
        if not (api.ROOT / source.project_id).is_dir():
            raise ValueError('Historical resources unavailable')
        if job.get('kind') not in ('inference', 'calibration') or job.get('split') == 'preview':
            raise ValueError('Not a full inference batch')
        evaluation = lifecycle.evaluated(job, _rules(job))
        metrics, counts = evaluation['metrics'], evaluation['counts']
        evaluated_rows = evaluation['results']
        coverage['quality_evaluated'] = metrics['evaluated']
        coverage['quality_evaluation_fraction'] = metrics['coverage']
    except (HTTPException, ValueError, RuntimeError, OSError, KeyError, TypeError):
        limitations.append('保存規則、來源或完整批次評估不可用；僅呈現已保存的處理數，不推算準確率。')
    if not rows:
        limitations.append('此工作沒有圖片結果，不能評估準確率。')
    if not any(coverage[field] for field in ('quality_labeled', 'classification_labeled', 'detection_reviewed')):
        limitations.append('沒有可用真值標註，不能宣稱品質、分類、偵測或計數準確率。')
    if failed:
        limitations.append('部分圖片執行失敗；指標的分母與涵蓋率以可評估圖片為準。')
    if any(row.get('decision') == 'UNKNOWN' or row.get('confidence_passed') is False for row in evaluated_rows):
        limitations.append('UNKNOWN／低信心表示無法確定；不能直接視為判錯。')
    if metrics.get('detection'):
        limitations.append('偵測指標僅評估保存流程在固定 ROI 內的預測；不是通用 COCO benchmark。')
    limitations.append('沿用工作保存的規則；未使用這批測試結果調整門檻。')
    return _facts(source, job['status'], len(rows), failed, coverage, metrics, counts,
                  _error_examples(evaluated_rows), limitations)


def register(app, api):
    @app.get('/api/projects/{pid}/agent/results/{kind}/{resource_id}')
    def result_route(pid: str, kind: Literal['job', 'session'], resource_id: str):
        return collect_result_context(api, ResultSource(project_id=pid, kind=kind, resource_id=resource_id))
