"""Bounded, side-effect-free resolution of model-proposed test operations."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from typing import Annotated, Literal, Union

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from . import lifecycle, pipelines, realtime


Identifier = Annotated[str, Field(min_length=1, max_length=128, strict=True)]


class RunImages(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    operation: Literal['run_images']
    version_id: Identifier
    image_ids: list[Identifier] = Field(min_length=1, max_length=10000)

    @field_validator('image_ids')
    @classmethod
    def distinct(cls, value):
        if len(value) != len(set(value)):
            raise ValueError('測試圖片不可重複')
        return value


class RunVideo(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    operation: Literal['run_video']
    pipeline_id: Identifier
    video_id: Identifier


ActionDraft = Annotated[Union[RunImages, RunVideo], Field(discriminator='operation')]
action_adapter = TypeAdapter(ActionDraft)


class ValidatedAction(BaseModel):
    model_config = ConfigDict(extra='forbid')
    proposal_id: str
    project_id: str
    context_revision: int
    operation: Literal['run_images', 'run_video']
    args: dict
    resource_fingerprints: dict[str, str]
    summary: str
    created_at: float
    expires_at: float


def canonical_fingerprint(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def resource_fingerprints(api, pid, draft):
    """Read and verify every bound resource; never construct or dispatch workers."""
    if isinstance(draft, RunImages):
        _, images, _, version = lifecycle.prepare_version_run(pid, draft.version_id, draft.image_ids)
        artifact = lifecycle.record('artifacts', pid, version['artifact_id'])
        return {f'version:{version["id"]}': canonical_fingerprint(version),
                f'artifact:{artifact["id"]}': canonical_fingerprint(artifact),
                **{f'image:{item["id"]}': canonical_fingerprint(lifecycle.source_snapshot(item)) for item in images}}
    flow = pipelines.get_pipeline(pid, draft.pipeline_id)
    pipelines.validate_pipeline(pid, flow)
    video, path = realtime.registered_video(pid, draft.video_id)
    fingerprints = {f'pipeline:{flow["id"]}': canonical_fingerprint(flow),
                    f'video:{video["id"]}': canonical_fingerprint({'record': video, 'sha256': lifecycle.sha(path)})}
    # validate_pipeline compares these frozen bindings to current records and
    # verifies model weights, source images and custom definitions without launch.
    for node in flow['nodes']:
        data = node['data']
        for name, kind in (('version_snapshot', 'version'), ('artifact_snapshot', 'artifact'),
                           ('definition_snapshot', 'definition')):
            if data.get(name):
                snapshot = data[name]
                fingerprints[f'{kind}:{snapshot["id"]}'] = canonical_fingerprint(snapshot)
    return fingerprints


def resolve_action(api, context, draft: ActionDraft) -> ValidatedAction:
    draft = action_adapter.validate_python(draft)
    pid = context.project_id
    with api.lock:
        if api.load_project(pid).revision != context.project_revision:
            raise HTTPException(409, '專案已變更，請重新取得建議')
        if isinstance(draft, RunImages):
            versions = {item['id'] for item in context.valid_versions}
            images = set(context.dataset_summary.get('image_ids', []))
            if draft.version_id not in versions or not set(draft.image_ids).issubset(images):
                raise ValueError('操作包含本次專案快照未提供的版本或圖片')
            version = lifecycle.record('versions', pid, draft.version_id)
            summary = f'使用版本「{version.get("name") or "已保存版本"}」測試 {len(draft.image_ids)} 張圖片'
        else:
            if draft.pipeline_id not in {item['id'] for item in context.pipelines} or draft.video_id not in {item['id'] for item in context.videos}:
                raise ValueError('操作包含本次專案快照未提供的應用或影片')
            flow = pipelines.get_pipeline(pid, draft.pipeline_id)
            video, _ = realtime.registered_video(pid, draft.video_id)
            summary = f'使用應用「{flow.get("name") or "已保存應用"}」測試影片「{video.get("name") or "已登錄影片"}」'
        fingerprints = resource_fingerprints(api, pid, draft)
        now = time.time()
        return ValidatedAction(proposal_id=uuid.uuid4().hex, project_id=pid,
                               context_revision=context.project_revision, operation=draft.operation,
                               args=draft.model_dump(exclude={'operation'}), resource_fingerprints=fingerprints,
                               summary=summary, created_at=now, expires_at=now+600)


def revalidate_action(api, action: ValidatedAction):
    if time.time() >= action.expires_at:
        raise HTTPException(409, '此測試建議已超過十分鐘，請重新取得建議')
    project = api.load_project(action.project_id)
    if project.revision != action.context_revision:
        raise HTTPException(409, '專案已變更，請重新取得測試建議')
    draft = action_adapter.validate_python({'operation': action.operation, **action.args})
    current = resource_fingerprints(api, action.project_id, draft)
    if current != action.resource_fingerprints:
        raise HTTPException(409, '版本或來源已變更，請重新取得測試建議')
    lifecycle.require_idle()
    return draft
