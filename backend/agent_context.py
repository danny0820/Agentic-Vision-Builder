"""Read-only, bounded project facts for Agent conversations and proposals."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import time
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from . import application_agent, lifecycle, pipelines


class AgentViewContext(BaseModel):
    model_config = ConfigDict(extra='forbid')
    project_id: str = Field(min_length=1, max_length=128)
    page: Literal['agent', 'label', 'flow', 'realtime'] = 'agent'
    flow_editor: Literal['models', 'application'] | None = None
    selected_node_id: str | None = Field(default=None, max_length=128)
    version_id: str | None = Field(default=None, max_length=128)
    pipeline_id: str | None = Field(default=None, max_length=128)
    video_id: str | None = Field(default=None, max_length=128)
    job_id: str | None = Field(default=None, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    has_unsaved_changes: bool = False


class EvidenceRef(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    id: str
    kind: Literal['project', 'dataset', 'version', 'job', 'session', 'evaluation']
    resource_id: str
    field: str
    value: JsonValue


class ProjectContext(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    project_id: str
    project_revision: int
    captured_at: float
    method: str
    mode: str
    view_context: AgentViewContext | None = None
    dataset_summary: dict[str, JsonValue]
    valid_versions: list[dict[str, JsonValue]]
    invalid_versions: list[dict[str, JsonValue]]
    jobs_summary: dict[str, JsonValue]
    sessions_summary: dict[str, JsonValue]
    global_busy: dict[str, JsonValue]
    evidence: list[EvidenceRef]
    pipelines: list[dict[str, JsonValue]] = Field(default_factory=list)
    videos: list[dict[str, JsonValue]] = Field(default_factory=list)


def _records(api, table, pid):
    if table not in ('versions', 'artifacts', 'jobs', 'pipelines', 'realtime_videos', 'realtime_sessions'):
        raise ValueError('Unsupported context resource')
    with api.db() as connection:
        return [json.loads(row['body']) for row in connection.execute(
            f'SELECT body FROM {table} WHERE project_id=? ORDER BY rowid DESC', (pid,))]


def _summary(rows, active):
    recent = []
    for item in rows[:20]:
        brief = {key: item[key] for key in ('id', 'status', 'kind', 'version_id', 'pipeline_id',
                                          'created_at', 'updated_at', 'started_at', 'finished_at') if key in item}
        brief['processed'] = item.get('processed_frames', len(item.get('results', [])))
        brief['failed'] = (sum(bool(row.get('error')) for row in item['results'])
                           if 'results' in item else None)
        recent.append(brief)
    return {'total': len(rows), 'active': sum(row.get('status') in active for row in rows), 'recent': recent}


def _dataset(api, pid, project):
    images = api.list_images(pid)
    if len(images) > 10000:
        raise HTTPException(422, '專案圖片超過 Agent 單次快照上限，請整理資料後重試')
    identifiers = [row['id'] for row in images]
    present = [iid for iid in identifiers if (api.ROOT / pid / f'{iid}.png').is_file()]
    present_ids = set(present)
    hashes = defaultdict(list)
    for row in images:
        hashes[row['sha']].append(row['id'])
    selected = project.image_sets.model_dump()
    invalid = sorted({iid for group in selected.values() for iid in group if iid not in identifiers})
    counts = Counter()
    with api.db() as connection:
        for row in connection.execute('SELECT annotation FROM images WHERE project_id=? AND removed=0', (pid,)):
            annotation = json.loads(row['annotation'])
            counts['quality'] += annotation.get('label', annotation.get('actual')) in ('OK', 'NG')
            counts['classification'] += bool(annotation.get('classification_label', annotation.get('actual_class')))
            counts['detection'] += annotation.get('detection_reviewed') is True
    external = {'configured': bool(project.training.dataset_path or project.training.dataset_id),
                'registered': False, 'content_checked': False}
    if project.training.dataset_id:
        # Only the explicitly associated project-owned manifest is summarized.
        path = api.ROOT / pid / 'classification-datasets' / project.training.dataset_id / 'dataset.json'
        if path.is_file() and path.stat().st_size <= 4 * 1024 * 1024:
            try:
                from .classification_datasets import summary
                value = summary(json.loads(path.read_text(encoding='utf-8')), project.training.dataset_id)
                external.update(registered=True, summary={key: value[key] for key in (
                    'id', 'image_count', 'classes', 'train_count', 'validation_count', 'split_source')})
            except (KeyError, TypeError, ValueError, OSError):
                external['summary_unavailable'] = True
    return {'image_count': len(images), 'image_ids': identifiers, 'available_image_ids': present,
            'missing_image_ids': [iid for iid in identifiers if iid not in present_ids],
            'duplicate_groups': [group for group in hashes.values() if len(group) > 1],
            'selected': selected, 'invalid_selected_ids': invalid, 'label_counts': dict(counts),
            'external_dataset': external, 'inspection': 'metadata_and_file_presence'}


def _version_summaries(api, pid, versions):
    # The legacy validator calls project_dir (which creates a missing directory).
    # Such resources cannot be valid: reject them before invoking that reader.
    directory_exists = (api.ROOT / pid).is_dir()
    catalog = application_agent.catalog(api, pid) if directory_exists else None
    published = {row['id']: row for row in (catalog or {}).get('published_versions', [])}
    valid_versions, invalid_versions = [], []
    for version in versions:
        if version.get('deleted_at'):
            continue
        item = {key: version[key] for key in ('id', 'name', 'method', 'artifact_id', 'rules', 'recognition_only') if key in version}
        if version['id'] in published:
            valid = True
        elif directory_exists and version.get('method') == 'patchcore':
            valid, _ = lifecycle.version_valid(pid, version)
        else:
            valid = False
        if valid:
            valid_versions.append(item)
        else:
            # Exception text may contain an OS path; never forward it to a model.
            item['reason'] = '模型權重、來源或校準資料已遺失／變更，版本不可使用'
            invalid_versions.append(item)
    return valid_versions, invalid_versions, catalog


def _pipelines(api, pid, rows):
    output = []
    for row in rows:
        if row.get('deleted_at'):
            continue
        item = {key: row[key] for key in ('id', 'name', 'version') if key in row}
        nodes = row.get('nodes', [])
        item['version_ids'] = [n['data']['version_id'] for n in nodes if n.get('data', {}).get('version_id')]
        item['artifact_ids'] = [n['data']['artifact_id'] for n in nodes if n.get('data', {}).get('artifact_id')]
        try:
            if not (api.ROOT / pid).is_dir() and any(n['data']['kind'] in ('classifier', 'detector') for n in nodes):
                raise ValueError('Model resources unavailable')
            pipelines.validate_pipeline(pid, row)
            item['valid'] = True
        except (ValueError, KeyError, TypeError, HTTPException, OSError, RuntimeError):
            item['valid'] = False
        if not item['valid']:
            item['reason'] = '流程或綁定模型不可使用，請在應用畫布檢查'
        output.append(item)
    return output


def _videos(api, pid, rows):
    result = []
    for row in rows:
        path = Path(row.get('path', '')) if row.get('source') == 'local' else api.ROOT / pid / 'realtime-videos' / row.get('filename', '')
        try:
            available = path.is_file() and path.stat().st_size > 0
        except OSError:
            available = False
        result.append({'id': row['id'], 'name': row.get('name', ''), 'source': row.get('source', 'upload'),
                       'available': available, 'content_checked': False})
    return result


def _validate_view(pid, view, project, resources):
    if view is None:
        return None
    view = AgentViewContext.model_validate(view).model_copy(deep=True)
    if view.project_id != pid:
        raise HTTPException(422, '頁面情境不屬於目前專案')
    for field, values in resources.items():
        value = getattr(view, field)
        if value and value not in {row['id'] for row in values if not row.get('deleted_at')}:
            raise HTTPException(422, f'頁面選取的 {field} 不存在於目前專案')
    node_ids = {node.id for node in project.workflow.nodes}
    if view.pipeline_id:
        flow = next(row for row in resources['pipeline_id'] if row['id'] == view.pipeline_id)
        node_ids.update(node['id'] for node in flow.get('nodes', []))
    if view.selected_node_id not in node_ids:
        view.selected_node_id = None
    return view


def collect_context(api, project_id: str, view_context: AgentViewContext | None = None) -> ProjectContext:
    """Retry one revision mismatch; never save drafts, load models or dispatch work."""
    for _ in range(2):
        project = api.load_project(project_id)
        versions = _records(api, 'versions', project_id)
        jobs = _records(api, 'jobs', project_id)
        sessions = _records(api, 'realtime_sessions', project_id)
        flows = _records(api, 'pipelines', project_id)
        videos = _records(api, 'realtime_videos', project_id)
        view = _validate_view(project_id, view_context, project, {
            'version_id': versions, 'job_id': jobs, 'session_id': sessions,
            'pipeline_id': flows, 'video_id': videos})
        dataset = _dataset(api, project_id, project)
        if any(len(rows) > 2000 for rows in (versions, flows, videos)):
            raise HTTPException(422, '專案資源超過 Agent 單次快照上限，請整理資源後重試')
        valid, invalid, _ = _version_summaries(api, project_id, versions)
        pipeline_summaries = _pipelines(api, project_id, flows)
        video_summaries = _videos(api, project_id, videos)
        active_jobs, active_sessions = {'queued', 'running'}, {'starting', 'running', 'stopping'}
        busy = {'busy': False, 'own_jobs': sum(j.get('status') in active_jobs for j in jobs),
                'own_sessions': sum(s.get('status') in active_sessions for s in sessions), 'other_projects_busy': False}
        with api.db() as connection:
            for table, states in (('jobs', active_jobs), ('realtime_sessions', active_sessions)):
                for row in connection.execute(f'SELECT project_id,body FROM {table}'):
                    if json.loads(row['body']).get('status') in states:
                        busy['busy'] = True
                        if row['project_id'] != project_id:
                            busy['other_projects_busy'] = True
        if api.load_project(project_id).revision != project.revision:
            continue
        evidence = []

        def add(kind, resource, field, value):
            evidence.append(EvidenceRef(id=f'context:{len(evidence) + 1}', kind=kind, resource_id=resource, field=field, value=value))

        add('project', project_id, 'revision', project.revision)
        add('project', project_id, 'valid_version_count', len(valid))
        for field in ('image_count', 'missing_image_ids', 'invalid_selected_ids', 'duplicate_groups', 'label_counts'):
            add('dataset', project_id, field, dataset[field])
        add('project', project_id, 'global_busy', busy)
        add('project', project_id, 'videos', video_summaries)
        add('project', project_id, 'pipelines', pipeline_summaries)
        for row in valid + invalid:
            add('version', row['id'], 'valid', row in valid)
        for kind, rows in (('job', jobs), ('session', sessions)):
            for row in rows[:20]:
                add(kind, row['id'], 'status', row['status'])
        return ProjectContext(project_id=project_id, project_revision=project.revision, captured_at=time.time(),
            method=project.method, mode=project.mode, view_context=view, dataset_summary=dataset,
            valid_versions=valid, invalid_versions=invalid, jobs_summary=_summary(jobs, active_jobs),
            sessions_summary=_summary(sessions, active_sessions), global_busy=busy, evidence=evidence,
            pipelines=pipeline_summaries, videos=video_summaries)
    raise HTTPException(409, '專案正在變更，請稍後重新取得狀態')


def register(app, api):
    from .agent_diagnostics import diagnose

    @app.get('/api/projects/{pid}/agent/context')
    def context_route(pid: str):
        context = collect_context(api, pid)
        return {'context': context.model_dump(), 'diagnostics': [item.model_dump() for item in diagnose(context)]}
