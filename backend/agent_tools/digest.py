"""Compact project digest that opens every Agent run (and context.refresh).

Only cheap reads: no source hashing, validity checks or model loading, and
never raw identifiers, only the ToolContext's short references. The text is
cached per project revision and per change of the project's records, so
repeated runs on an unchanged project cost no database parsing.

The formatting helpers here are shared by the other tool modules so every
tool reports numbers, ages and labels the same way.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import sqlite3
import threading
import time

from fastapi import HTTPException

from .registry import ToolContext, ToolError


METHOD_NAMES = {'patchcore': 'PatchCore 異常檢測', 'classifier': '影像分類', 'detector': '物件偵測',
                'pixel_compare': '像素差異（練習）'}
# Workstation default weights when the training panel's path is empty.
WEIGHT_ENV = {'patchcore': 'PATCHCORE_MODEL_PATH', 'classifier': 'CLASSIFIER_MODEL_PATH',
              'detector': 'DETECTOR_MODEL_PATH'}
MODE_NAMES = {'train': '訓練流程', 'inference': '檢測流程'}
SPLIT_NAMES = {'train': '訓練', 'calibration': '校準', 'test': '測試', 'unassigned': '未分配', 'all': '全部'}
JOB_KINDS = {'training': '訓練', 'inference': '圖片檢測', 'calibration': '校準'}
JOB_STATUS = {'queued': '排隊中', 'running': '執行中', 'completed': '完成', 'failed': '失敗',
              'cancelled': '已取消'}
SESSION_STATUS = {'starting': '啟動中', 'running': '執行中', 'stopping': '停止中', 'completed': '完成',
                  'stopped': '已停止', 'failed': '失敗'}
ACTIVE_JOB = ('queued', 'running')
ACTIVE_SESSION = ('starting', 'running', 'stopping')
# Same wording as components/job-activity.tsx.
STAGE_NAMES = {'queued': '等待工作開始', 'prepare': '準備訓練資料', 'load_model': '載入特徵模型',
               'loading_model': '載入模型', 'features': '擷取正常特徵', 'projection': '投影正常特徵',
               'coreset_init': '初始化抽樣距離', 'coreset': '選取代表性特徵', 'save_bank': '保存記憶庫',
               'save_model': '保存模型', 'training': '模型訓練', 'train': '模型訓練', 'validation': '驗證模型',
               'inference': '執行檢測', 'cleanup_required': '等待子程序回收'}
RULE_KEYS = {'patchcore': ('threshold', 'pixel_threshold', 'min_area'),
             'classifier': ('confidence', 'normal_classes'),
             'detector': ('confidence', 'class_names', 'expected_count')}
# Live camera inspections are started by you and only end when you stop them.
CAMERA_LABEL = '即時相機檢測'
# Local paths never reach the model or the timeline. Quoted paths are removed
# whole; unquoted Windows paths may contain spaces, so they run to the last
# separator of the clause and then to a file extension or the end of a word.
_QUOTED_PATH = re.compile(r'''(['"])(?:[A-Za-z]:[\\/]|\\\\|/|~[\\/])(?:(?!\1)[^\n])*\1''')
_WINDOWS_PATH = re.compile(r'(?:[A-Za-z]:[\\/]|\\\\)(?:[^\'"，。；：:\n]*[\\/])?'
                           r'(?:[^\\/\'"，。；：:,\n]{0,80}?\.[A-Za-z0-9]{1,8}\b|[^\s\'"，。；：:]*)')
_POSIX_PATH = re.compile(r'/(?:[^\s/\'"]+/)+[^\s\'"，。；]*')

_CACHE: dict[tuple, str] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_LIMIT = 24


# ---------------------------------------------------------------------------
# Shared formatting

def num(value, digits: int = 4):
    """Round floats to a few significant digits; whole numbers become ints."""
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        rounded = float(f'{value:.{digits}g}')
        return int(rounded) if rounded.is_integer() and abs(rounded) < 1e12 else rounded
    return value


def ago(timestamp, now: float | None = None) -> str:
    if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool) or not math.isfinite(timestamp):
        return ''
    seconds = max(0., (now or time.time()) - timestamp)
    if seconds < 90:
        return '剛剛'
    if seconds < 3600:
        return f'{round(seconds / 60)} 分鐘前'
    if seconds < 172800:
        return f'{round(seconds / 3600)} 小時前'
    return f'{round(seconds / 86400)} 天前'


def quote(text, limit: int = 24) -> str:
    text = ' '.join(str(text or '').split())
    return f'「{text[:limit]}…」' if len(text) > limit else f'「{text}」'


def short(text, limit: int = 60) -> str:
    text = ' '.join(str(text or '').split())
    return text if len(text) <= limit else text[:limit - 1] + '…'


def clean_error(value, limit: int = 160) -> str:
    """Error text for the model and timeline: no local paths, bounded, no trailing period."""
    detail = str(getattr(value, 'detail', value) or '')[:4000]
    detail = _QUOTED_PATH.sub(r'\1…\1', detail)
    detail = _POSIX_PATH.sub('…', _WINDOWS_PATH.sub('…', detail))
    return short(detail, limit).rstrip('。；. ') or '未知錯誤'


_PYDANTIC = ((re.compile(r'^Value error, '), ''),
             (re.compile(r'^Input should be greater than or equal to (.+)$'), r'需 ≥ \1'),
             (re.compile(r'^Input should be less than or equal to (.+)$'), r'需 ≤ \1'),
             (re.compile(r'^Input should be greater than (.+)$'), r'需 > \1'),
             (re.compile(r'^Input should be less than (.+)$'), r'需 < \1'),
             (re.compile(r'^Input should be a multiple of (.+)$'), r'需為 \1 的倍數'),
             (re.compile(r'^Input should be a valid integer.*$'), '需為整數'),
             (re.compile(r'^Input should be a valid number.*$'), '需為數字'),
             (re.compile(r'^Input should be a valid boolean.*$'), '需為 true 或 false'),
             (re.compile(r'^Field required$'), '缺少此欄位'),
             (re.compile(r'^Extra inputs are not permitted$'), '不支援此欄位'))


def field_errors(exc, prefix: str = '參數不正確') -> ToolError:
    """A pydantic ValidationError as one short zh ToolError the model can act on."""
    parts = []
    for error in exc.errors(include_input=False)[:4]:
        message = str(error.get('msg', ''))
        for pattern, replacement in _PYDANTIC:
            message = pattern.sub(replacement, message)
        location = '.'.join(str(part) for part in error.get('loc', ()))
        parts.append(f'{location} {message}' if location else message)
    return ToolError(f'{prefix}：' + '；'.join(parts))


def ref(ctx: ToolContext, kind: str, identifier) -> str | None:
    """Short reference, or None when the record no longer exists (never a raw id)."""
    if not isinstance(identifier, str) or not identifier:
        return None
    alias = ctx.alias(kind, identifier)
    return alias if alias != identifier else None


def job_label(kind, split=None) -> str:
    if split == 'preview':
        return '節點試跑'
    return JOB_KINDS.get(kind, '工作')


def split_label(split) -> str:
    return SPLIT_NAMES.get(split, str(split))


def rule_facts(method, rules) -> dict:
    """The decision rules that matter for a method, compacted."""
    out = {}
    if not isinstance(rules, dict):
        return out
    for key in RULE_KEYS.get(method, ()):
        value = rules.get(key)
        if isinstance(value, list):
            if value:
                out[key] = [short(item, 20) for item in value[:8]]
        elif value is not None:
            out[key] = num(value)
    return out


# ---------------------------------------------------------------------------
# Shared project facts

def image_membership(project, method: str | None = None) -> dict[str, tuple[set, set]]:
    """{split: (members, selected)} for a method (default: the current one).

    Train and calibration images belong to the method's train workspace, test
    images to its inference workspace. Members include node uploads that are
    not selected for the next run; `selected` is what jobs actually use.
    """
    method = method or project.method
    train = project.workspaces.get(f'{method}:train') or project
    test = project.workspaces.get(f'{method}:inference') or project
    result = {}
    for split, workspace in (('train', train), ('calibration', train), ('test', test)):
        selected = set(getattr(workspace.image_sets, split))
        collection = workspace.image_collections or workspace.image_sets
        result[split] = (set(getattr(collection, split)) | selected, selected)
    return result


def golden_id(project):
    workspace = project.workspaces.get(f'{project.method}:train') or project
    return workspace.golden_id


def active_work(api) -> list[dict]:
    """Queued/running jobs and active realtime sessions in every project.

    `live` marks a running camera session: it never ends on its own, so
    waiting for it would hang until you stop it.
    """
    items = []
    with api.db() as connection:
        for row in connection.execute(
                "SELECT id, project_id, json_extract(body,'$.kind') AS kind, json_extract(body,'$.split') AS split "
                "FROM jobs WHERE json_extract(body,'$.status') IN ('queued','running')"):
            items.append({'work_kind': 'job', 'id': row['id'], 'project_id': row['project_id'],
                          'label': job_label(row['kind'], row['split']), 'live': False})
        try:
            rows = connection.execute(
                "SELECT id, project_id, json_extract(body,'$.status') AS status, "
                "json_extract(body,'$.source.kind') AS source FROM realtime_sessions "
                "WHERE json_extract(body,'$.status') IN ('starting','running','stopping')").fetchall()
        except sqlite3.OperationalError:
            rows = []
        items += [{'work_kind': 'session', 'id': row['id'], 'project_id': row['project_id'],
                   'label': CAMERA_LABEL if row['source'] == 'camera' else '影片工作',
                   'live': row['source'] == 'camera' and row['status'] != 'stopping'} for row in rows]
    return items


def describe_work(ctx: ToolContext, items: list[dict]) -> str:
    parts = []
    for item in items[:3]:
        if ctx.project_id and item['project_id'] == ctx.project_id:
            alias = ref(ctx, item['work_kind'], item['id'])
            parts.append(f'{item["label"]} {alias}' if alias else item['label'])
        else:
            parts.append(f'其他專案的{item["label"]}')
    return '、'.join(parts)


def require_idle(ctx: ToolContext):
    """One heavy job at a time; explain who is busy and how to proceed."""
    items = active_work(ctx.api)
    if not items:
        return
    running = describe_work(ctx, items)
    if any(item['live'] for item in items):
        raise ToolError(f'工作站正在執行{running}；即時相機檢測不會自行結束，要先請你在即時檢測頁按「停止」，'
                        '才能開始其他重量級工作。',
                        hint='即時相機檢測是對方啟動的：不要用 jobs.wait 等它，也不能停止它；請對方停止後再試。')
    own = [alias for alias in (ref(ctx, item['work_kind'], item['id']) for item in items
                               if ctx.project_id and item['project_id'] == ctx.project_id) if alias]
    raise ToolError(f'工作站一次只能執行一個重量級工作（執行中：{running}），要等它結束或取消後再試。',
                    hint=(f'用 jobs.wait 等 {"、".join(own[:3])} 結束後再試，或請對方取消。' if own
                          else '這是其他專案的工作，jobs.wait 無法等待；請對方等它結束或取消後再試。'))


# ---------------------------------------------------------------------------
# Digest

def _counts(connection, table: str, pid: str | None) -> tuple:
    """Row count and MAX(rowid) of a project's rows (every project's when pid is None)."""
    where, params = (' WHERE project_id=?', (pid,)) if pid else ('', ())
    try:
        row = connection.execute(f'SELECT COUNT(*) AS n, IFNULL(MAX(rowid),0) AS m FROM {table}{where}',
                                 params).fetchone()
        return row['n'], row['m']
    except sqlite3.OperationalError:
        return 0, 0


def _key(api, pid: str) -> tuple:
    """Changes whenever anything shown in the digest can change.

    Jobs and sessions are stored with INSERT OR REPLACE, which gives the row a
    new rowid on every write; MAX(rowid) over all projects therefore detects
    any status change, including the busy line, without parsing job bodies.
    """
    with api.db() as connection:
        row = connection.execute("SELECT json_extract(body,'$.revision') AS revision FROM projects WHERE id=?",
                                 (pid,)).fetchone()
        parts = [pid, row['revision'] if row else None]
        for table in ('images', 'artifacts', 'versions', 'pipelines', 'realtime_videos'):
            parts += _counts(connection, table, pid)
        for table in ('jobs', 'realtime_sessions'):
            parts += _counts(connection, table, None)
        try:
            parts.append(connection.execute("SELECT COUNT(*) AS n FROM label_datasets "
                                            "WHERE json_extract(body,'$.deleted_at') IS NULL").fetchone()['n'])
        except sqlite3.OperationalError:
            parts.append(0)
    # Ages in the text stay roughly right without re-rendering on every call.
    parts.append(int(time.time() // 300))
    return tuple(parts)


def _rows(connection, query: str, params: tuple) -> list:
    try:
        return connection.execute(query, params).fetchall()
    except sqlite3.OperationalError:
        return []


def _select(connection, table: str, pid: str, fields: tuple, limit: int, live: bool = False) -> list:
    """Most recently written rows of a project table with a few JSON fields extracted (a.b → a_b)."""
    columns = ', '.join(f"json_extract(body,'$.{field}') AS {field.replace('.', '_')}" for field in fields)
    where = " AND json_extract(body,'$.deleted_at') IS NULL" if live else ''
    return _rows(connection, f'SELECT id, {columns} FROM {table} WHERE project_id=?{where} '
                             f'ORDER BY rowid DESC LIMIT {int(limit)}', (pid,))


def _images_line(ctx: ToolContext, project, images: list[dict]) -> str:
    # Detector and classifier training reads the imported dataset, never these images.
    apart = '；訓練用的標註資料集另計，見訓練設定' if project.method in ('detector', 'classifier') else ''
    if not images:
        return f'圖片：0 張（需要時交棒 images.upload{apart}）'
    ids = {image['id'] for image in images}
    membership = image_membership(project)
    used = set()
    parts = []
    for split in ('train', 'calibration', 'test'):
        members, selected = membership[split]
        members &= ids
        selected &= ids
        used |= members
        if members:
            text = f'{split_label(split)} {len(members)}'
            if len(selected) != len(members):
                text += f'（已選 {len(selected)}）'
            parts.append(text)
    unassigned = len(ids - used)
    if unassigned:
        parts.append(f'未分配 {unassigned}')
    line = f'圖片 {len(images)} 張：' + '、'.join(parts) + (f'（{apart[1:]}）' if apart else '')
    golden = golden_id(project)
    if golden in ids:
        line += f'｜定位基準圖 {ref(ctx, "image", golden)}'
    return line


def _render(api, ctx: ToolContext, pid: str) -> str:
    now = time.time()
    project = api.load_project(pid)
    images = api.list_images(pid)
    method = project.method
    lines = [f'專案 {ref(ctx, "project", pid)}{quote(project.name, 30)}：{METHOD_NAMES.get(method, method)}，'
             f'目前在{MODE_NAMES.get(project.mode, project.mode)}（修訂 {project.revision}）',
             _images_line(ctx, project, images)]
    if method != 'pixel_compare':
        training = (project.workspaces.get(f'{method}:train') or project).training
        keys = ('size', 'epochs', 'batch') if method != 'patchcore' else ('size', 'coreset_ratio')
        line = '訓練設定：' + '、'.join(f'{key} {num(getattr(training, key))}' for key in keys)
        if method != 'patchcore':
            # Classifier/detector training reads the imported dataset, never the project's image sets.
            line += '、訓練資料集 ' + ('已匯入' if training.dataset_path or training.dataset_id
                                  else '未匯入（images.upload split=train）')
        # Training refuses to start without readable weights (lifecycle.start_training).
        path = training.model_path.strip() or os.getenv(WEIGHT_ENV.get(method, ''), '')
        line += '、初始權重 ' + ('未設定（只能由對方填：ui.focus training.field.model_path）'
                              if not path or not Path(path).is_file()
                              else '已填寫' if training.model_path.strip() else '用工作站預設')
        lines.append(line)
    calibration = project.calibrations.get(method)
    if calibration:
        rules = calibration.get('rules') or {}
        rule = (f'threshold {num(rules.get("threshold"))}' if method == 'patchcore'
                else f'confidence {num(rules.get("confidence"))}')
        source = ref(ctx, 'job', calibration.get('job_id'))
        lines.append(f'已保存校準：{rule}' + (f'（{source}）' if source else ''))
    with api.db() as connection:
        # Only the fields shown below are extracted; job bodies hold whole result lists.
        versions = _select(connection, 'versions', pid, ('name', 'method', 'recognition_only'), 8, live=True)
        artifacts = _select(connection, 'artifacts', pid, ('method', 'job_id', 'imported'), 6, live=True)
        jobs = _select(connection, 'jobs', pid, ('kind', 'status', 'split', 'progress', 'total', 'created',
                                                 'version_id', 'artifact_id', 'error', 'cancel_requested'), 5)
        pipelines = _select(connection, 'pipelines', pid, ('name', 'version'), 6)
        videos = _select(connection, 'realtime_videos', pid, ('name',), 6)
        sessions = _select(connection, 'realtime_sessions', pid,
                           ('status', 'pipeline_id', 'processed_frames', 'error', 'source.kind'), 4)
        datasets = _rows(connection, "SELECT COUNT(*) AS n FROM label_datasets "
                         "WHERE json_extract(body,'$.deleted_at') IS NULL", ())
    active = project.active_versions.get(method)
    if versions:
        parts = []
        for row in versions:
            text = f'{ref(ctx, "version", row["id"])}{quote(row["name"], 20)} {row["method"]}'
            if row['id'] == active:
                text += '（使用中）'
            if row['recognition_only']:
                text += '（僅辨識）'
            parts.append(text)
        lines.append('檢測版本：' + '；'.join(parts))
    else:
        lines.append('檢測版本：無（需先訓練、校準並交棒 version.publish）')
    if artifacts:
        parts = []
        for row in artifacts:
            source = ref(ctx, 'job', row['job_id'])
            note = '（匯入）' if row['imported'] else f'（{source}）' if source else ''
            parts.append(f'{ref(ctx, "artifact", row["id"])} {row["method"]}{note}')
        lines.append('模型產物：' + '；'.join(parts))
    if jobs:
        parts = []
        for row in jobs:
            text = f'{ref(ctx, "job", row["id"])} {job_label(row["kind"], row["split"])}'
            version = ref(ctx, 'version', row['version_id'])
            if version:
                text += f'（{version}）'
            status = row['status']
            text += f' {JOB_STATUS.get(status, status)}'
            if status in ACTIVE_JOB and row['total']:
                text += f' {row["progress"] or 0}/{row["total"]}'
                if row['cancel_requested']:
                    text += '（取消中）'
            elif status == 'completed' and row['kind'] == 'training':
                artifact = ref(ctx, 'artifact', row['artifact_id'])
                text += f'→{artifact}' if artifact else ''
            elif status == 'failed' and row['error']:
                text += f'：{clean_error(row["error"], 40)}'
            age = ago(row['created'], now)
            parts.append(f'{text}（{age}）' if age else text)
        lines.append('最近工作：' + '；'.join(parts))
    if pipelines:
        lines.append('應用流程：' + '；'.join(
            f'{ref(ctx, "pipeline", row["id"])}{quote(row["name"], 20)} v{row["version"]}' for row in pipelines))
    if videos:
        lines.append('影片：' + '；'.join(f'{ref(ctx, "video", row["id"])}{quote(row["name"], 24)}' for row in videos))
    shown = [row for row in sessions if row['status'] in ACTIVE_SESSION] or sessions[:1]
    if shown:
        parts = []
        for row in shown:
            notes = [note for note in (ref(ctx, 'pipeline', row['pipeline_id']),
                                       '相機' if row['source_kind'] == 'camera' else None) if note]
            text = (f'{ref(ctx, "session", row["id"])}' + (f'（{"，".join(notes)}）' if notes else '')
                    + f' {SESSION_STATUS.get(row["status"], row["status"])}，{row["processed_frames"] or 0} 影格')
            if row['status'] == 'failed' and row['error']:
                text += f'：{clean_error(row["error"], 40)}'
            parts.append(text)
        lines.append('影片工作：' + '；'.join(parts))
    busy = active_work(api)
    lines.append(f'工作站：忙碌（{describe_work(ctx, busy)}）' if busy else '工作站：閒置')
    count = datasets[0]['n'] if datasets else 0
    if count:
        lines.append(f'標註資料集：{count} 個（用 context.label_datasets 查看）')
    return '\n'.join(lines)


def build(api, ctx: ToolContext) -> str:
    """Compact zh project facts with short references only."""
    pid = ctx.require_project()
    try:
        key = _key(api, pid)
    except sqlite3.Error:
        key = None
    if key is not None:
        with _CACHE_LOCK:
            cached = _CACHE.get(key)
        if cached is not None:
            return cached
    try:
        text = _render(api, ctx, pid)
    except HTTPException as exc:
        raise ToolError(f'無法讀取專案狀態：{clean_error(exc)}') from exc
    if key is not None:
        with _CACHE_LOCK:
            if len(_CACHE) >= _CACHE_LIMIT:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[key] = text
    return text
