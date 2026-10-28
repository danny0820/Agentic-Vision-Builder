"""Read-only project facts: digest, image lists, diagnostics, projects, versions."""
import threading
import time
from typing import Literal

from fastapi import HTTPException
from pydantic import Field

from .. import labeling, lifecycle
from . import digest
from .digest import clean_error, golden_id, image_membership, quote, ref, rule_facts, short, split_label
from .registry import Args, ToolContext, ToolError, ToolResult, tool


# version_valid hashes every source image and model file; results are reused
# while versions, artifacts and the project revision are unchanged.
_VALIDITY: dict[tuple, tuple[float, dict]] = {}
_VALIDITY_LOCK = threading.Lock()
VALIDITY_TTL = 60


class NoArgs(Args):
    pass


@tool('context.refresh', title='更新專案狀態', domain='context', risk='R0', executor='server', args=NoArgs,
      description='重新讀取專案摘要；專案有變更後才需要。',
      describe=lambda args: '重新讀取專案狀態')
def refresh(ctx: ToolContext, args: NoArgs):
    return ToolResult(summary='已更新專案狀態', data={'digest': digest.build(ctx.api, ctx)})


class ImagesArgs(Args):
    split: Literal['all', 'train', 'calibration', 'test', 'unassigned'] = 'all'
    offset: int = Field(default=0, ge=0, le=10000)
    limit: int = Field(default=20, ge=1, le=50)


def _image_sets(image_id: str, membership: dict, golden) -> list[str]:
    sets = []
    for split, (members, selected) in membership.items():
        if image_id in members:
            sets.append(split if image_id in selected else f'{split}:未選')
    if image_id == golden:
        sets.append('golden')
    return sets


@tool('context.images', title='圖片清單', domain='context', risk='R0', executor='server', args=ImagesArgs,
      description='列出圖片參照與所屬集合（:未選＝在該節點但未選用）。',
      describe=lambda args: f'查看{split_label(args.split)}圖片清單')
def images(ctx: ToolContext, args: ImagesArgs):
    pid = ctx.require_project()
    project = ctx.api.load_project(pid)
    membership = image_membership(project)
    golden = golden_id(project)
    rows = ctx.api.list_images(pid)
    listed = []
    for row in rows:
        sets = _image_sets(row['id'], membership, golden)
        in_split = [item for item in sets if item.split(':')[0] in ('train', 'calibration', 'test')]
        if args.split == 'unassigned' and in_split:
            continue
        if args.split not in ('all', 'unassigned') and not any(item.split(':')[0] == args.split for item in sets):
            continue
        listed.append((row, sets))
    page = listed[args.offset:args.offset + args.limit]
    items = [{'ref': ref(ctx, 'image', row['id']), 'name': short(row['name'], 40), 'w': row['width'],
              'h': row['height'], 'sets': sets} for row, sets in page]
    data = {'total': len(listed), 'offset': args.offset, 'images': items}
    if args.offset + len(page) < len(listed):
        data['more'] = True
    return ToolResult(summary=f'{split_label(args.split)}圖片 {len(listed)} 張', data=data)


@tool('context.diagnose', title='專案診斷', domain='context', risk='R0', executor='server', args=NoArgs,
      description='檢查遺失圖片、無效版本／應用、重複圖片與忙碌（會驗證檔案，較慢）。',
      describe=lambda args: '檢查專案的資料、版本與應用是否可用')
def diagnose(ctx: ToolContext, args: NoArgs):
    from ..agent_context import collect_context
    from ..agent_diagnostics import diagnose as rules

    pid = ctx.require_project()
    try:
        context = collect_context(ctx.api, pid)
    except (OSError, RuntimeError) as exc:
        raise ToolError(f'無法完成專案檢查：{clean_error(exc)}') from exc
    dataset = context.dataset_summary
    refs = {
        'INVALID_VERSION': [ref(ctx, 'version', row['id']) for row in context.invalid_versions],
        'MISSING_IMAGE_SOURCE': [ref(ctx, 'image', iid) for iid in dataset['missing_image_ids'][:6]],
        'DUPLICATE_IMAGES': ['='.join(filter(None, (ref(ctx, 'image', iid) for iid in group[:4])))
                             for group in dataset['duplicate_groups'][:3]],
        'INVALID_PIPELINE': [ref(ctx, 'pipeline', row['id']) for row in context.pipelines if not row['valid']],
        'INVALID_VIDEO_SOURCE': [ref(ctx, 'video', row['id']) for row in context.videos if not row['available']],
    }
    issues = []
    for item in rules(context):
        issue = {'code': item.code, 'severity': item.severity, 'message': item.message}
        listed = [value for value in refs.get(item.code, []) if value]
        if listed:
            issue['refs'] = listed
        issues.append(issue)
    errors = sum(item['severity'] == 'error' for item in issues)
    warnings = sum(item['severity'] == 'warning' for item in issues)
    data = {'issues': issues, 'valid_versions': [value for value in (
        ref(ctx, 'version', row['id']) for row in context.valid_versions) if value]}
    counts = [text for count, text in ((errors, f'{errors} 個錯誤'), (warnings, f'{warnings} 個提醒')) if count]
    summary = f'發現{"、".join(counts)}' if counts else '沒有發現阻擋問題'
    return ToolResult(summary=summary, data=data)


@tool('context.projects', title='專案清單', domain='context', risk='R0', executor='server', args=NoArgs,
      needs_project=False, description='列出最近 20 個專案。',
      describe=lambda args: '查看專案清單')
def projects(ctx: ToolContext, args: NoArgs):
    api = ctx.api
    with api.db() as connection:
        ids = [row['id'] for row in connection.execute(
            "SELECT id FROM projects WHERE json_extract(body,'$.deleted_at') IS NULL ORDER BY rowid DESC LIMIT 20")]
        counts = {row['project_id']: row['n'] for row in connection.execute(
            'SELECT project_id, COUNT(*) AS n FROM images WHERE removed=0 GROUP BY project_id')}
    items = []
    for pid in ids:
        try:
            project = api.load_project(pid)
        except HTTPException:
            continue
        item = {'ref': ref(ctx, 'project', pid), 'name': short(project.name, 40), 'method': project.method,
                'mode': project.mode, 'images': counts.get(pid, 0)}
        if pid == ctx.project_id:
            item['current'] = True
        items.append(item)
    return ToolResult(summary=f'共 {len(items)} 個專案', data={'projects': items})


def _validity_key(api, pid: str) -> tuple:
    with api.db() as connection:
        row = connection.execute("SELECT json_extract(body,'$.revision') AS revision FROM projects WHERE id=?",
                                 (pid,)).fetchone()
        parts = [pid, row['revision'] if row else None]
        for table in ('versions', 'artifacts'):
            counts = connection.execute(f'SELECT COUNT(*) AS n, IFNULL(MAX(rowid),0) AS m FROM {table} '
                                        'WHERE project_id=?', (pid,)).fetchone()
            parts += [counts['n'], counts['m']]
    return tuple(parts)


def _version_validity(api, pid: str, version: dict, known: dict) -> tuple[bool, str | None]:
    if version['id'] not in known:
        # The legacy validator creates a missing project directory; such versions cannot be valid.
        known[version['id']] = (lifecycle.version_valid(pid, version) if (api.ROOT / pid).is_dir()
                                else (False, '模型檔案不存在'))
    return known[version['id']]


@tool('context.versions', title='檢測版本', domain='context', risk='R0', executor='server', args=NoArgs,
      description='列出檢測版本的可用性、使用中與判定規則（會驗證檔案）。',
      describe=lambda args: '檢查檢測版本是否可用')
def versions(ctx: ToolContext, args: NoArgs):
    api = ctx.api
    pid = ctx.require_project()
    project = api.load_project(pid)
    key = _validity_key(api, pid)
    with _VALIDITY_LOCK:
        cached = _VALIDITY.get(key)
    known = dict(cached[1]) if cached and time.time() - cached[0] < VALIDITY_TTL else {}
    checked_at = cached[0] if known else time.time()
    items = []
    for version in lifecycle.records('versions', pid):
        if version.get('deleted_at'):
            continue
        valid, reason = _version_validity(api, pid, version, known)
        item = {'ref': ref(ctx, 'version', version['id']), 'name': short(version.get('name'), 40),
                'method': version.get('method'), 'artifact': ref(ctx, 'artifact', version.get('artifact_id')),
                'valid': valid}
        if not valid:
            item['reason'] = clean_error(reason, 60)
        if version.get('recognition_only'):
            item['recognition_only'] = True
        if project.active_versions.get(version.get('method')) == version['id']:
            item['active'] = True
        rules = rule_facts(version.get('method'), version.get('rules'))
        if rules and not version.get('recognition_only'):
            item['rules'] = rules
        items.append(item)
        if len(items) >= 20:
            break
    with _VALIDITY_LOCK:
        if len(_VALIDITY) >= 8 and key not in _VALIDITY:
            _VALIDITY.pop(next(iter(_VALIDITY)))
        _VALIDITY[key] = (checked_at, known)
    usable = sum(item['valid'] for item in items)
    return ToolResult(summary=f'{len(items)} 個版本，{usable} 個可用', data={'versions': items})


@tool('context.label_datasets', title='標註資料集', domain='context', risk='R0', executor='server', args=NoArgs,
      needs_project=False, description='列出標註資料集（全站共用）與標註進度。',
      describe=lambda args: '查看標註資料集')
def label_datasets(ctx: ToolContext, args: NoArgs):
    with labeling.connect(ctx.api) as connection:
        rows = labeling.dataset_summaries(connection)
    modes = {'detection': '物件偵測', 'classification': '影像分類', 'binary': '正常／異常'}
    items = [{'ref': ref(ctx, 'dataset', row['id']), 'name': short(row['name'], 40),
              'mode': row['mode'], 'classes': [short(name, 20) for name in row['classes'][:12]],
              'images': row['image_count'], 'labeled': row['labeled_count']} for row in rows[:20]]
    summary = '、'.join(f'{quote(row["name"], 12)}{modes.get(row["mode"], "")} {row["labeled"]}/{row["images"]}'
                       for row in items[:3]) or '尚無標註資料集'
    return ToolResult(summary=summary, data={'datasets': items})

