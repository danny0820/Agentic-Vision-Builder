"""Annotation datasets (shared by every project): open, look, suggest drafts, move on.

Suggestions are drafts in the label workbench; saving them is a handoff
(label.save) so you confirm every annotation yourself.
"""
from typing import Literal

from fastapi import HTTPException
from pydantic import Field, ValidationError, model_validator

from .. import labeling
from .digest import clean_error, ref, short
from .images import compact_jpeg
from .registry import Args, ToolContext, ToolError, ToolResult, tool


MODES = {'detection': '物件偵測', 'classification': '影像分類', 'binary': '正常／異常'}
LABELS = {'normal': '正常', 'anomaly': '異常'}


def _image(ctx: ToolContext, value: str):
    """(row, dataset) of a label image reference, both verified as not deleted."""
    image_id = ctx.resolve('label_image', value)
    with labeling.connect(ctx.api) as connection:
        row = connection.execute('SELECT * FROM label_images WHERE id=? AND removed=0', (image_id,)).fetchone()
        if row is None:
            raise ToolError(f'標註圖片 {value} 已刪除。')
        try:
            dataset = labeling.dataset_row(connection, row['dataset_id'])
        except HTTPException as exc:
            raise ToolError(f'{value} 所屬的標註資料集已刪除。') from exc
        return row, dataset


class OpenArgs(Args):
    dataset: str
    image: str | None = None


@tool('label.open', title='開啟標註', domain='label', risk='R1', executor='client', args=OpenArgs,
      needs_project=False, page='label', anchor=lambda args: 'label.dataset-select',
      description='開啟標註資料集（與圖片）；目前圖片有未保存標註時會被拒絕。',
      describe=lambda args: f'開啟標註資料集 {args.dataset}' + (f' 的 {args.image}' if args.image else ''))
def open_dataset(ctx: ToolContext, args: OpenArgs):
    dataset_id = ctx.resolve('dataset', args.dataset)
    with labeling.connect(ctx.api) as connection:
        labeling.dataset_row(connection, dataset_id)
    image_id = None
    if args.image:
        row, _ = _image(ctx, args.image)
        if row['dataset_id'] != dataset_id:
            raise ToolError(f'{args.image} 不屬於 {args.dataset}。')
        image_id = row['id']
    return {'dataset_id': dataset_id, 'image_id': image_id}


class ViewArgs(Args):
    image: str


@tool('label.view_image', title='查看標註圖', domain='label', risk='R0', executor='server', args=ViewArgs,
      needs_project=False,
      description='查看標註圖與目前標註（需你允許看圖）。',
      describe=lambda args: f'查看標註圖片 {args.image}')
def view_image(ctx: ToolContext, args: ViewArgs):
    if not ctx.allow_images:
        raise ToolError('你尚未允許 J.A.R.V.I.S. 查看圖片；可在輸入框旁開啟「允許查看圖片」。',
                        hint='不看圖就不要建議標註框；需要時請對方開啟「允許查看圖片」。')
    row, dataset = _image(ctx, args.image)
    image = labeling.serialize_image(row)
    try:
        payload = compact_jpeg(labeling.image_path(ctx.api, row['dataset_id'], row['id']))
    except (OSError, ValueError) as exc:
        raise ToolError(f'無法讀取這張標註圖片：{clean_error(exc)}') from exc
    boxes = [{key: round(box[key], 4) if key != 'class_id' else box[key]
              for key in ('class_id', 'x', 'y', 'w', 'h')} for box in image['boxes'][:30]]
    annotation = {'reviewed': image['reviewed']}
    if boxes or dataset['mode'] == 'detection':
        annotation['boxes'] = boxes
    if image['label']:
        annotation['label'] = image['label']
    if image['class_id'] is not None:
        annotation['class_id'] = image['class_id']
    data = {'image': args.image, 'dataset': ref(ctx, 'dataset', row['dataset_id']), 'name': short(row['name'], 40),
            'mode': dataset['mode'], 'classes': [short(name, 20) for name in dataset['classes'][:20]],
            'width': row['width'], 'height': row['height'], 'annotation': annotation}
    state = '已標註' if image['reviewed'] else '未標註'
    return ToolResult(summary=f'已查看 {args.image}（{MODES.get(dataset["mode"], "")}，{state}）', data=data,
                      image={'mime_type': payload['mime_type'], 'data': payload['data'],
                             'name': f'{args.image}.jpg'})


class SuggestBox(Args):
    class_id: int = Field(ge=0)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)


class SuggestArgs(Args):
    image: str = Field(description='li#：目前開啟、要標註的圖片')
    boxes: list[SuggestBox] | None = Field(default=None, max_length=200, description='偵測；[]＝沒有物件')
    label: Literal['normal', 'anomaly'] | None = Field(default=None, description='正常／異常')
    class_id: int | None = Field(default=None, ge=0, description='影像分類')

    @model_validator(mode='after')
    def one_kind(self):
        provided = [self.boxes is not None, self.label is not None, self.class_id is not None]
        if sum(provided) != 1:
            raise ValueError('boxes、label、class_id 必須剛好提供一種（依資料集標註方式）')
        return self


def _describe_suggest(args: SuggestArgs) -> str:
    if args.boxes is not None:
        return f'為 {args.image} 建議 {len(args.boxes)} 個標註框' if args.boxes else f'建議 {args.image} 沒有物件'
    if args.label:
        return f'建議 {args.image} 標為「{LABELS[args.label]}」'
    return f'建議 {args.image} 分類為類別 {args.class_id}'


@tool('label.suggest', title='建議標註', domain='label', risk='R1', executor='client', args=SuggestArgs,
      needs_project=False, page='label', anchor=lambda args: 'label.canvas', describe=_describe_suggest,
      description='把建議標註放入目前開啟圖片的草稿（虛線，不保存）；image 必須是畫面上開著的那張；三種擇一。')
def suggest(ctx: ToolContext, args: SuggestArgs):
    # The page refuses when it shows another image, so boxes never land on the wrong picture.
    row, _ = _image(ctx, args.image)
    if args.boxes is None:
        return {'image_id': row['id'], 'boxes': None, 'label': args.label, 'class_id': args.class_id}
    boxes = []
    for index, box in enumerate(args.boxes):
        try:
            checked = labeling.Box.model_validate(box.model_dump())
        except ValidationError as exc:
            raise ToolError(f'第 {index + 1} 個框超出圖片範圍：x＋w 與 y＋h 都不可超過 1。') from exc
        boxes.append({key: round(getattr(checked, key), 4) if key != 'class_id' else checked.class_id
                      for key in ('class_id', 'x', 'y', 'w', 'h')})
    return {'image_id': row['id'], 'boxes': boxes, 'label': None, 'class_id': None}


class NextArgs(Args):
    unreviewed_only: bool = True


@tool('label.next', title='下一張標註', domain='label', risk='R1', executor='client', args=NextArgs,
      needs_project=False, page='label', anchor=lambda args: 'label.next',
      description='前往下一張圖片（有未保存標註時會被拒絕）。',
      describe=lambda args: '前往下一張未標註圖片' if args.unreviewed_only else '前往下一張圖片')
def next_image(ctx: ToolContext, args: NextArgs):
    return {'unreviewed_only': args.unreviewed_only}
