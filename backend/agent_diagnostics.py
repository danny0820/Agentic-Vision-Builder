"""Deterministic blockers derived exclusively from a project snapshot."""
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .agent_context import ProjectContext


class Diagnostic(BaseModel):
    model_config = ConfigDict(extra='forbid')
    code: str
    severity: Literal['info', 'warning', 'error']
    message: str
    evidence_ids: list[str]
    destination: Literal['label', 'flow', 'realtime', 'results'] | None


def diagnose(context: ProjectContext) -> list[Diagnostic]:
    output = []

    def add(code, severity, message, destination, fields, resources=None):
        refs = [item.id for item in context.evidence if item.field in fields and
                (resources is None or item.resource_id in resources)]
        output.append(Diagnostic(code=code, severity=severity, message=message, destination=destination, evidence_ids=refs))

    data = context.dataset_summary
    if not context.valid_versions:
        add('NO_VALID_VERSION', 'warning', '尚無可用的保存版本；使用既有模型測試前需先保存有效版本。', 'flow', {'valid_version_count'})
    if context.invalid_versions:
        add('INVALID_VERSION', 'error', '部分保存版本的模型或來源已失效，不能用於測試。', 'flow', {'valid'},
            {row['id'] for row in context.invalid_versions})
    if not data['image_count']:
        add('NO_IMAGES', 'warning', '本專案尚未加入圖片。', 'flow', {'image_count'})
    if data['missing_image_ids']:
        add('MISSING_IMAGE_SOURCE', 'error', '部分圖片來源已遺失；請重新加入或選擇可用圖片。', 'flow', {'missing_image_ids'})
    if data['invalid_selected_ids']:
        add('INVALID_SOURCE_SELECTION', 'error', '目前工作區選取的圖片已移除。', 'flow', {'invalid_selected_ids'})
    if data['duplicate_groups']:
        add('DUPLICATE_IMAGES', 'warning', '圖片含相同內容，測試資料仍需通過訓練／校準來源排除檢查。', 'flow', {'duplicate_groups'})
    if not context.videos:
        add('NO_VIDEO', 'info', '若要測試影片，請先在此專案加入影片。', 'realtime', {'videos'})
    elif any(not row['available'] for row in context.videos):
        add('INVALID_VIDEO_SOURCE', 'error', '部分已登錄影片的來源遺失或為空。', 'realtime', {'videos'})
    if any(not row['valid'] for row in context.pipelines):
        add('INVALID_PIPELINE', 'error', '部分應用流程或綁定模型不可使用，請先檢查應用畫布。', 'flow', {'pipelines'})
    if context.global_busy['busy']:
        add('GLOBAL_BUSY', 'warning', '工作站已有工作執行中；請等待完成或在原工作區取消後再提交測試。', None, {'global_busy'})
    if context.view_context and context.view_context.has_unsaved_changes:
        add('UNSAVED_DRAFT', 'info', '目前頁面有未儲存變更；測試只使用已保存的版本與應用。', 'flow', {'revision'})
    return output
