"""Immutable, freely assembled inference flows alongside existing workspaces."""
import copy
import hashlib
import json
import time
from typing import Literal

import cv2
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import lifecycle
from .pipeline_runtime import PipelineExecutor, json_copy, validate_graph

router = APIRouter()
api = None


def register(app, module):
    global api
    api = module
    with api.db() as connection:
        connection.execute('CREATE TABLE IF NOT EXISTS pipelines(id TEXT PRIMARY KEY, project_id TEXT NOT NULL, body TEXT NOT NULL)')
        connection.execute('CREATE INDEX IF NOT EXISTS idx_pipelines_project ON pipelines(project_id)')
    app.include_router(router)


class NodeData(BaseModel):
    model_config = ConfigDict(extra='forbid')
    kind: Literal['input', 'detection_roi', 'detector', 'tracker', 'object_crop', 'preprocess', 'classifier', 'custom_logic', 'result']
    label: str | None = Field(default=None, max_length=160)
    artifact_id: str | None = Field(default=None, max_length=128)
    definition_id: str | None = Field(default=None, max_length=128)
    definition_version: int | None = Field(default=None, ge=1)
    params: dict = Field(default_factory=dict)


class Position(BaseModel):
    x: float = Field(ge=-100000, le=100000)
    y: float = Field(ge=-100000, le=100000)


class Node(BaseModel):
    model_config = ConfigDict(extra='ignore')
    id: str = Field(min_length=1, max_length=128)
    position: Position
    data: NodeData


class Edge(BaseModel):
    model_config = ConfigDict(extra='ignore')
    id: str = Field(min_length=1, max_length=128)
    source: str = Field(min_length=1, max_length=128)
    target: str = Field(min_length=1, max_length=128)


class PipelineCreate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(min_length=1, max_length=160)
    nodes: list[Node] = Field(min_length=2, max_length=40)
    edges: list[Edge] = Field(max_length=80)


def get_pipeline(pid, identifier):
    api.load_project(pid)
    with api.db() as connection:
        row = connection.execute('SELECT body FROM pipelines WHERE id=? AND project_id=?', (identifier, pid)).fetchone()
    if row is None:
        raise HTTPException(404, '找不到此專案的檢測流程版本')
    return json.loads(row['body'])


@router.get('/api/projects/{pid}/pipelines')
def list_pipelines(pid):
    api.load_project(pid)
    with api.db() as connection:
        return [json.loads(row['body']) for row in connection.execute(
            'SELECT body FROM pipelines WHERE project_id=? ORDER BY rowid DESC', (pid,))]


@router.get('/api/projects/{pid}/pipelines/{identifier}')
def pipeline_detail(pid, identifier):
    return get_pipeline(pid, identifier)


@router.delete('/api/projects/{pid}/pipelines/{identifier}')
def delete_pipeline(pid, identifier):
    from .realtime import ACTIVE

    api.load_project(pid)
    with api.lock:
        with api.db() as connection:
            row = connection.execute(
                'SELECT id FROM pipelines WHERE id=? AND project_id=?', (identifier, pid)
            ).fetchone()
            if row is None:
                raise HTTPException(404, '找不到此專案的檢測流程版本')
            sessions = connection.execute(
                'SELECT body FROM realtime_sessions WHERE project_id=?', (pid,)
            ).fetchall()
            if any(
                (session := json.loads(item['body'])).get('pipeline_id') == identifier
                and session.get('status') in ACTIVE
                for item in sessions
            ):
                raise HTTPException(409, '此流程版本正在檢測，請先停止檢測再刪除')
            connection.execute(
                'DELETE FROM pipelines WHERE id=? AND project_id=?', (identifier, pid)
            )
    return {'deleted_id': identifier}


@router.post('/api/projects/{pid}/pipelines')
def save_pipeline(pid, body: PipelineCreate):
    api.load_project(pid)
    flow = json_copy(body.model_dump(exclude_none=True))
    flow['name'] = flow['name'].strip()
    if not flow['name']:
        raise ValueError('請輸入流程名稱')
    order = validate_graph(flow)
    with api.lock:
        for node in order:
            data = node['data']
            if data['kind'] in ('detector', 'classifier'):
                artifact_id = data.get('artifact_id')
                if not artifact_id:
                    raise ValueError(f'{data.get("label") or data["kind"]} 尚未選取模型產物')
                artifact = lifecycle.record('artifacts', pid, artifact_id)
                if artifact.get('method') != data['kind'] or artifact.get('deleted_at'):
                    raise ValueError('模型產物類型與節點不符或已刪除')
                lifecycle.artifact_resource(pid, artifact)
                data['artifact_snapshot'] = copy.deepcopy(artifact)
            elif data['kind'] == 'custom_logic':
                from .custom_nodes import get_definition
                if not data.get('definition_id') or not data.get('definition_version'):
                    raise ValueError('自訂節點必須選擇已儲存的定義版本')
                definition = get_definition(api, data['definition_id'], data['definition_version'])
                data['definition_snapshot'] = copy.deepcopy(definition)
                from .custom_runner import params_with_defaults, pixel_params
                data['params'] = params_with_defaults(data.get('params', {}), definition['params_schema'])
                # Validate normalized lines without storing converted pixels.
                pixel_params(data['params'], definition['params_schema'], {'width': 1, 'height': 1})
        previous = list_pipelines(pid)
        version = max((item['version'] for item in previous if item['name'] == flow['name']), default=0) + 1
        flow.update(id=api.uid(), project_id=pid, version=version, created_at=time.time())
        flow['content_hash'] = hashlib.sha256(json.dumps(
            {'nodes': flow['nodes'], 'edges': flow['edges']}, sort_keys=True, ensure_ascii=False,
            allow_nan=False, separators=(',', ':')).encode('utf-8')).hexdigest()
        flow = json_copy(flow)
        with api.db() as connection:
            connection.execute('INSERT INTO pipelines VALUES(?,?,?)', (flow['id'], pid, json.dumps(flow, ensure_ascii=False)))
    return flow


def build_executor(pid, flow, **kwargs):
    digest = hashlib.sha256(json.dumps(
        {'nodes': flow['nodes'], 'edges': flow['edges']}, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(',', ':')).encode('utf-8')).hexdigest()
    if flow.get('content_hash') != digest:
        raise ValueError('流程內容雜湊不符，版本可能已被修改，請重新儲存')
    resources = {}
    for node in validate_graph(flow):
        data = node['data']
        if data['kind'] in ('detector', 'classifier'):
            artifact = lifecycle.record('artifacts', pid, data['artifact_id'])
            snapshot = data.get('artifact_snapshot')
            if snapshot is None or artifact != snapshot or artifact.get('deleted_at'):
                raise ValueError('流程綁定的模型產物已變更，請重新建立流程版本')
            resources[node['id']] = lifecycle.artifact_resource(pid, artifact)
        elif data['kind'] == 'custom_logic':
            from .custom_nodes import get_definition, validate_definition
            snapshot = data.get('definition_snapshot')
            if snapshot is None:
                raise ValueError('流程缺少自訂節點程式快照')
            validate_definition(snapshot)
            if snapshot.get('id') != data.get('definition_id') or snapshot.get('version') != data.get('definition_version'):
                raise ValueError('自訂節點版本參照與程式快照不符')
            stored = get_definition(api, data['definition_id'], data['definition_version'])
            if stored != snapshot:
                raise ValueError('自訂節點定義與保存的快照不符')
    return PipelineExecutor(flow, resources, **kwargs)


class PreviewRequest(BaseModel):
    image_id: str = Field(min_length=1, max_length=128)


@router.post('/api/projects/{pid}/pipelines/{identifier}/preview')
def preview_pipeline(pid, identifier, body: PreviewRequest):
    # Keep the same workstation mutex for preview, training, and live sessions.
    with api.lock:
        lifecycle.require_idle()
        flow = get_pipeline(pid, identifier)
        api.image_row(pid, body.image_id)
        image = cv2.imread(str(api.project_dir(pid) / f'{body.image_id}.png'))
        if image is None:
            raise ValueError('無法讀取預覽圖片')
        executor = build_executor(pid, flow)
        try:
            executor.warmup()
            return executor.process(image, 1, source=f'image:{body.image_id}')
        finally:
            executor.close()
