"""Annotation datasets (shared by every project): open a dataset and move between images.

The model never proposes boxes, classes or labels: you annotate and save every
image yourself.
"""
from fastapi import HTTPException

from .. import labeling
from .registry import Args, ToolContext, ToolError, tool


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
      description='開啟標註資料集（與圖片）；目前圖片有未保存標註或標註對話框開著時會被拒絕。',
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


class NextArgs(Args):
    unreviewed_only: bool = True


@tool('label.next', title='下一張標註', domain='label', risk='R1', executor='client', args=NextArgs,
      needs_project=False, page='label', anchor=lambda args: 'label.next',
      description='前往下一張圖片（有未保存標註或標註對話框開著時會被拒絕）。',
      describe=lambda args: '前往下一張未標註圖片' if args.unreviewed_only else '前往下一張圖片')
def next_image(ctx: ToolContext, args: NextArgs):
    return {'unreviewed_only': args.unreviewed_only}
