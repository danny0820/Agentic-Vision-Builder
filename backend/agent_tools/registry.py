"""Single catalogue of Agent operations.

Every operation is declared once with its argument schema, risk level,
executor and the sentence shown in the run timeline. The runtime derives the
Gemini function declarations and the UI tool list from this registry, so the
model can never request an operation that is not listed here.

Risk levels: R0 reads, R1 changes only unsaved drafts or the view, R2 starts
compute that persists nothing except job/session records. Persistent
operations are never tools; the model hands them off with ``ui.handoff``.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import inspect
import json
import math
import re
import sqlite3
import time
from typing import Any, Callable, Literal
import unicodedata

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict


Risk = Literal['R0', 'R1', 'R2']
# server: executed in the backend; client: executed by the browser command
# bus; pause: suspends the run until a user answer, handoff or job finishes.
Executor = Literal['server', 'client', 'pause']
Page = Literal['any', 'agent', 'flow.models', 'flow.application', 'label', 'realtime']


class Args(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class ToolError(Exception):
    """A user-correctable failure reported back to the model, never a crash.

    The message is the sentence shown to you in the timeline: no tool names
    and no refs such as v1 or j7. `hint` is optional guidance only the model
    reads (tool names and refs allowed).
    """

    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.hint = (hint or '').strip()


@dataclass
class ToolResult:
    ok: bool = True
    summary: str = ''
    data: dict = field(default_factory=dict)
    # Optional multimodal payload: {'mime_type': 'image/jpeg', 'data': base64, 'name': 'x.jpg'}
    image: dict | None = None
    # Small UI-only facts (never sent to the model): scalars show on the timeline row,
    # nested values are page directives such as {'follow': {'kind': 'job', 'id': ...}}.
    ui: dict | None = None
    # Guidance only the model reads (tool names and refs allowed).
    hint: str = ''


@dataclass(frozen=True)
class Tool:
    name: str
    title: str
    domain: str
    risk: Risk
    executor: Executor
    args: type[Args]
    description: str
    # (args) or (args, ctx) -> timeline sentence; ctx.display() gives readable names.
    describe: Callable[..., str]
    # server: (ctx, args) -> ToolResult
    # client: (ctx, args) -> dict  resolved command arguments for the browser
    # pause:  (ctx, args) -> dict  payload for the pending wait
    run: Callable[..., Any]
    page: Page = 'any'
    needs_project: bool = True
    # Common `reason`/`todo` fields are injected unless the tool opts out.
    annotate: bool = True
    anchor: Callable[[Any], str | None] | None = None
    schema_patch: Callable[[dict], dict] | None = None
    # client: seconds the page may take before the run pauses (CLIENT_TIMEOUT otherwise).
    timeout: int | None = None


TOOLS: dict[str, Tool] = {}
NAME = re.compile(r'^[a-z][a-z_]*(\.[a-z][a-z_]*)?$')


def tool(name: str, *, title: str, domain: str, risk: Risk, executor: Executor, args: type[Args],
         description: str, describe: Callable[..., str], page: Page = 'any', needs_project: bool = True,
         annotate: bool = True, anchor: Callable[[Any], str | None] | None = None,
         schema_patch: Callable[[dict], dict] | None = None, timeout: int | None = None):
    if not NAME.match(name) or name in TOOLS:
        raise ValueError(f'invalid or duplicate tool name: {name}')

    def register(fn):
        TOOLS[name] = Tool(name=name, title=title, domain=domain, risk=risk, executor=executor, args=args,
                           description=description, describe=describe, run=fn, page=page,
                           needs_project=needs_project, annotate=annotate, anchor=anchor,
                           schema_patch=schema_patch, timeout=timeout)
        return fn
    return register


_DESCRIBE_TAKES_CTX: dict[Callable[..., str], bool] = {}


def describe_step(item: Tool, args, ctx: ToolContext) -> str:
    """The tool's timeline sentence; describe may take (args) or (args, ctx)."""
    takes = _DESCRIBE_TAKES_CTX.get(item.describe)
    if takes is None:
        try:
            parameters = list(inspect.signature(item.describe).parameters.values())
        except (TypeError, ValueError):
            parameters = []
        positional = [parameter for parameter in parameters
                      if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)]
        takes = len(positional) >= 2 or any(parameter.kind == parameter.VAR_POSITIONAL for parameter in parameters)
        _DESCRIBE_TAKES_CTX[item.describe] = takes
    return item.describe(args, ctx) if takes else item.describe(args)


# ---------------------------------------------------------------------------
# Deterministic short references. Aliases are derived from SQLite row order so
# they stay stable across runs and conversations without extra storage.

# kind: (table, project scope column or None, alias prefix, creation-order SQL).
# Jobs, artifacts, versions and sessions are rewritten with INSERT OR REPLACE,
# so rowid is not stable for them; first assignment follows creation time.
REF_KINDS: dict[str, tuple[str, str | None, str, str]] = {
    'image': ('images', 'project_id', 'img', 'rowid'),
    'version': ('versions', 'project_id', 'v', "json_extract(body,'$.created'), rowid"),
    'artifact': ('artifacts', 'project_id', 'a', "json_extract(body,'$.created'), rowid"),
    'job': ('jobs', 'project_id', 'j', "json_extract(body,'$.created'), rowid"),
    'session': ('realtime_sessions', 'project_id', 's', "json_extract(body,'$.started_at'), rowid"),
    'pipeline': ('pipelines', 'project_id', 'p', "json_extract(body,'$.created_at'), rowid"),
    'video': ('realtime_videos', 'project_id', 'vid', "json_extract(body,'$.created_at'), rowid"),
    'project': ('projects', None, 'P', 'rowid'),
    'dataset': ('label_datasets', None, 'd', "json_extract(body,'$.created'), rowid"),
    'label_image': ('label_images', None, 'li', 'rowid'),
}
ALIAS = re.compile(r'^([A-Za-z]+)(\d{1,6})$')


class ToolContext:
    """Per-step view of the run handed to tool handlers."""

    def __init__(self, api, run: dict, emit: Callable[[str, dict], None] | None = None):
        self.api = api
        self.run = run
        # Appends a timeline event (type, data) to the run's event log.
        self.emit = emit or (lambda kind, data: None)
        self._ids: dict[str, list[str]] = {}
        self._labels: dict[tuple[str, str], str | None] = {}

    @property
    def project_id(self) -> str | None:
        return self.run.get('project_id')

    @property
    def view(self) -> dict:
        return self.run.get('view') or {}

    @property
    def allow_images(self) -> bool:
        return bool(self.run.get('allow_images'))

    def require_project(self) -> str:
        if not self.project_id:
            raise ToolError('目前沒有開啟專案',
                            hint='先用 project.open 開啟既有專案，或用 ui.handoff（project.create）請使用者建立。')
        return self.project_id

    def _ordered(self, kind: str) -> list[str | None]:
        """Alias number n maps to index n-1; numbers are assigned once and kept.

        Assignments live in agent_refs, so a ref keeps pointing at the same
        record across steps, runs and conversations even when rows are
        rewritten or new records appear.
        """
        if kind not in self._ids:
            table, scope_column, _, order = REF_KINDS[kind]
            scope = self.require_project() if scope_column else ''
            # Only records without a number yet are ordered: json_extract
            # parses the whole body, and job bodies hold full result lists.
            where = f'{scope_column}=? AND ' if scope_column else ''
            query = (f'SELECT id FROM {table} WHERE {where}'
                     f'id NOT IN (SELECT id FROM agent_refs WHERE scope=? AND kind=?) ORDER BY {order}')
            params = ((scope,) if scope_column else ()) + (scope, kind)
            with self.api.db() as connection:
                _ensure_ref_table(connection)
                known = {row['id']: row['n'] for row in connection.execute(
                    'SELECT id,n FROM agent_refs WHERE scope=? AND kind=?', (scope, kind))}
                try:
                    fresh = [row['id'] for row in connection.execute(query, params)]
                except sqlite3.OperationalError:  # Optional tables may not exist yet.
                    fresh = []
                if fresh:
                    start = max(known.values(), default=0) + 1
                    assigned = [(scope, kind, start + offset, identifier) for offset, identifier in enumerate(fresh)]
                    connection.executemany('INSERT OR IGNORE INTO agent_refs VALUES(?,?,?,?)', assigned)
                    known.update({identifier: number for _, _, number, identifier in assigned})
            ordered: list[str | None] = [None] * max(known.values(), default=0)
            for identifier, number in known.items():
                ordered[number - 1] = identifier
            self._ids[kind] = ordered
        return self._ids[kind]

    def alias(self, kind: str, identifier: str | None) -> str | None:
        if not identifier:
            return None
        for _ in range(2):
            ids = self._ordered(kind)
            if identifier in ids:
                return f'{REF_KINDS[kind][2]}{ids.index(identifier) + 1}'
            self._ids.pop(kind, None)
        return identifier

    def resolve(self, kind: str, value: str | None) -> str:
        name = KIND_NAMES.get(kind, kind)
        prefix = REF_KINDS[kind][2]
        if not isinstance(value, str) or not value.strip():
            raise ToolError(f'沒有指定{name}', hint=f'請填{name}的短參照（{prefix}#）。')
        value = value.strip()
        match = ALIAS.match(value)
        ids = self._ordered(kind)
        if match and match[1] == prefix:
            index = int(match[2]) - 1
            if 0 <= index < len(ids) and ids[index]:
                return ids[index]
        if value in ids:
            return value
        raise ToolError(f'找不到指定的{name}',
                        hint=f'「{value[:40]}」不是有效的{name}參照（{prefix}#）；請先用 context.* 或 pipeline.catalog '
                             '查詢可用的參照，不要捏造。')

    def resolve_many(self, kind: str, values: list[str]) -> list[str]:
        resolved = [self.resolve(kind, value) for value in values]
        if len(set(resolved)) != len(resolved):
            raise ToolError('清單裡有重複的項目', hint='參照清單含有重複項目；每個參照只列一次。')
        return resolved

    def work(self) -> list[dict]:
        """Jobs/sessions started by this run (only these may be cancelled)."""
        return self.run.setdefault('work', [])

    def label(self, kind: str, value) -> str | None:
        """Readable name of a ref or id, or None when it does not resolve.

        Versions, pipelines, projects, datasets and custom nodes give their
        name, images, videos and label images their file name, jobs
        `{kind} HH:MM` and sessions `影片工作 HH:MM`.
        """
        if not isinstance(value, str) or not value.strip():
            return None
        key = (kind, value.strip())
        if key not in self._labels:
            try:
                self._labels[key] = _record_label(self, kind, key[1])
            except Exception:  # Labels are cosmetic; never fail a step over one.
                self._labels[key] = None
        return self._labels[key]

    def display(self, kind: str, value) -> str:
        """Readable label for text shown to you; falls back to the ref itself."""
        return self.label(kind, value) or (value.strip() if isinstance(value, str) else '')


_REF_TABLE_READY = False


def _ensure_ref_table(connection):
    global _REF_TABLE_READY
    if not _REF_TABLE_READY:
        connection.execute('CREATE TABLE IF NOT EXISTS agent_refs(scope TEXT NOT NULL, kind TEXT NOT NULL, '
                           'n INTEGER NOT NULL, id TEXT NOT NULL, PRIMARY KEY(scope, kind, n), '
                           'UNIQUE(scope, kind, id))')
        _REF_TABLE_READY = True


KIND_NAMES = {'image': '圖片', 'version': '檢測版本', 'artifact': '模型', 'job': '工作', 'session': '影片工作',
              'pipeline': '應用', 'video': '影片', 'project': '專案', 'dataset': '標註資料集',
              'label_image': '標註圖片'}


# ---------------------------------------------------------------------------
# Readable labels for text shown to you (the model keeps the short refs)

# Columns read for a label; json_extract keeps large job bodies out of Python.
_LABEL_COLUMNS = {
    'image': 'name', 'label_image': 'name',
    'version': "json_extract(body,'$.name') AS name", 'pipeline': "json_extract(body,'$.name') AS name",
    'project': "json_extract(body,'$.name') AS name", 'dataset': "json_extract(body,'$.name') AS name",
    'video': "json_extract(body,'$.name') AS name",
    # One call parses a (large) job body once and returns a JSON array.
    'job': "json_extract(body,'$.kind','$.split','$.created') AS facts",
    'session': "json_extract(body,'$.started_at') AS at",
    'artifact': "json_extract(body,'$.method') AS method, json_extract(body,'$.created') AS at",
}
LABEL_LIMIT = 28


def _clip(text, limit: int = LABEL_LIMIT) -> str:
    text = ' '.join(str(text or '').split())
    return text if len(text) <= limit else text[:limit - 1] + '…'


def _timed(text: str, at) -> str:
    if isinstance(at, (int, float)) and not isinstance(at, bool) and math.isfinite(at) and at > 0:
        return f'{text} {time.strftime("%H:%M", time.localtime(at))}'
    return text


def _custom_label(api, value: str) -> str | None:
    from .pipeline import custom_aliases

    identifier = next((key for key, alias in custom_aliases(api).items() if alias == value), value)
    with api.db() as connection:
        row = connection.execute("SELECT json_extract(body,'$.name') AS name FROM custom_node_versions "
                                 'WHERE id=? ORDER BY version DESC LIMIT 1', (identifier,)).fetchone()
    return _clip(row['name']) if row and row['name'] else None


def _record_label(ctx: ToolContext, kind: str, value: str) -> str | None:
    if kind == 'custom':
        return _custom_label(ctx.api, value)
    if kind not in _LABEL_COLUMNS:
        return None
    try:
        identifier = ctx.resolve(kind, value)
    except ToolError:
        return None
    with ctx.api.db() as connection:
        row = connection.execute(f'SELECT {_LABEL_COLUMNS[kind]} FROM {REF_KINDS[kind][0]} WHERE id=?',
                                 (identifier,)).fetchone()
    if row is None:
        return None
    if kind == 'job':
        from .digest import job_label
        job_kind, split, at = json.loads(row['facts'])
        return _timed(job_label(job_kind, split), at)
    if kind == 'session':
        return _timed('影片工作', row['at'])
    if kind == 'artifact':
        from .digest import METHOD_NAMES
        return _timed(f'{METHOD_NAMES.get(row["method"], row["method"] or "")}模型', row['at'])
    return _clip(row['name']) if row['name'] else None


REF_TOKEN = re.compile(r'(?<![A-Za-z0-9_])(img|vid|li|cn|[vajspPd])(\d{1,6})(?![A-Za-z0-9_])')
REF_PREFIXES = {'img': 'image', 'vid': 'video', 'li': 'label_image', 'cn': 'custom', 'v': 'version',
                'a': 'artifact', 'j': 'job', 's': 'session', 'p': 'pipeline', 'P': 'project', 'd': 'dataset'}
QUOTED = re.compile(r'「[^「」]*」')
# Application node kinds and the names the canvas shows for them.
APPLICATION_LABELS = {'input': '影片／相機輸入', 'detection_roi': '檢測區域', 'detector': '物件偵測', 'tracker': '物件追蹤',
                      'object_crop': '物件裁切', 'preprocess': '模型前處理', 'classifier': '分類模型',
                      'custom_logic': '自訂功能', 'result': '檢查結果'}
# (number of tools it was built from, tool and handoff names, node kinds in brackets, labels by kind)
_CODE_PATTERNS: tuple[int, re.Pattern, re.Pattern, dict[str, str]] | None = None
CHAIN = re.compile(r'[A-Za-z_]+(?:[ \t]*(?:→|->)[ \t]*[A-Za-z_]+)+')
SNAKE = re.compile(r'(?<![\w.])[a-z]+(?:_[a-z]+)+(?![\w.])')


def _code_patterns() -> tuple[re.Pattern, re.Pattern, dict[str, str]]:
    """Tool names, bracketed node kinds and kind labels, for the codes Gemini sometimes writes in text for you."""
    global _CODE_PATTERNS
    if _CODE_PATTERNS is None or _CODE_PATTERNS[0] != len(TOOLS):
        from ..contracts import LABELS
        from .ui import HANDOFF_TARGETS

        names = sorted({name for name in TOOLS if '.' in name} | set(HANDOFF_TARGETS), key=len, reverse=True)
        labels = {**APPLICATION_LABELS, **LABELS}
        kinds = '|'.join(map(re.escape, sorted(labels, key=len, reverse=True)))
        tool = rf'`?(?<![\w.])(?:{"|".join(map(re.escape, names))})(?![\w.])(?:（[^（）]*）|\([^()]*\))?`?'
        _CODE_PATTERNS = (
            len(TOOLS),
            # 「執行影片測試 realtime.test_video」, 「（calibration.save）」, 「先用 ui.navigate（page=flow）切換」
            re.compile(rf'[ \t]*(?:(?:使用|用|呼叫|透過)[ \t]*)?(?:[（(]{tool}[）)]|{tool})'),
            # 「訓練資料 (train_input)」, 「(`custom_logic`)」, 「(validation / publish)」
            re.compile(rf'[ \t]*[（(]\s*`?(?:{kinds})`?(?:\s*[/／、,，]\s*`?(?:{kinds})`?)*\s*[）)]'),
            labels,
        )
    return _CODE_PATTERNS[1], _CODE_PATTERNS[2], _CODE_PATTERNS[3]


def plain(text):
    """Text shown to you without tool names, with node kinds as the canvas names them."""
    if not isinstance(text, str) or not text:
        return text
    tools, kinds, labels = _code_patterns()
    cleaned = kinds.sub('', tools.sub('', text))
    # 「train_input→crop→preprocess」 and lone snake_case kinds such as custom_logic.
    cleaned = CHAIN.sub(lambda match: '→'.join(
        labels.get(part, part) for part in re.split(r'[ \t]*(?:→|->)[ \t]*', match[0])), cleaned)
    cleaned = SNAKE.sub(lambda match: labels.get(match[0], match[0]), cleaned)
    if cleaned == text:
        return text
    # A removed name leaves the space that separated it from the Chinese around it.
    cleaned = re.sub(r'(?<=[^ -~\s])[ \t]+(?=[^ -~\s])', '', cleaned)
    return re.sub(r'[ \t]{2,}', ' ', cleaned).strip()


def readable_error(text):
    """A failure as the timeline shows it: clauses written for Gemini (they name
    tools or ask it to hand off) and bracketed field names stay in the error
    only the model reads."""
    if not isinstance(text, str) or not text:
        return text
    tools = _code_patterns()[0]
    clauses = re.split(r'(?<=[；。])', text)
    kept = ''.join(clause for clause in clauses if not tools.search(clause) and '交棒' not in clause).strip()
    kept = re.sub(r'[ \t]*（[^（）]*[A-Za-z_]+[=_.][^（）]*）', '', kept)
    if not kept:
        return plain(text)
    return plain(kept[:-1] + '。' if kept[-1] in '；，、' else kept)


def _wide(text: str, index: int) -> bool:
    return 0 <= index < len(text) and unicodedata.east_asian_width(text[index]) in ('W', 'F')


def _spelled(text: str, label: str, start: int, end: int) -> bool:
    """The ref is part of its own name as written (version 「transistor v1」 as transistor v1)."""
    index = text.find(label, max(0, end - len(label)))
    while index != -1 and index <= start:
        if index + len(label) >= end:
            return True
        index = text.find(label, index + 1)
    return False


def _beside(text: str, label: str, start: int, end: int) -> bool:
    """The name is already written right next to its ref (vid1「a.mp4」, a.mp4 vid1)."""
    return (text[end:].lstrip().startswith((f'「{label}」', label))
            or text[:start].rstrip().endswith((f'「{label}」', label)))


def humanize(text, ctx: ToolContext | None):
    """Text shown to you: refs (v1, j7, img3 ...) become 「readable labels」 and
    tool names or node kinds Gemini wrote are dropped.

    Quoted names, labels this context already produced, names written out over
    their own ref and unknown refs stay as they are. Only text shown to you
    passes through here; the model keeps refs.
    """
    if not isinstance(text, str) or not text:
        return text
    text = plain(text)
    if ctx is None or not REF_TOKEN.search(text):
        return text
    protected = [match.span() for match in QUOTED.finditer(text)]
    for label in {value for value in ctx._labels.values() if value}:
        start = text.find(label)
        while start != -1:
            protected.append((start, start + len(label)))
            start = text.find(label, start + len(label))
    pieces, last = [], 0
    for match in REF_TOKEN.finditer(text):
        start, end = match.span()
        # 「name」v3 is a name with its version number, never a ref.
        if (start and text[start - 1] == '」') or any(left <= start < right for left, right in protected):
            continue
        label = ctx.label(REF_PREFIXES[match[1]], match[0])
        if not label or _spelled(text, label, start, end):
            continue
        beside = _beside(text, label, start, end)
        # 「」 already separates the label from Chinese text; drop the ASCII space.
        if start > last and text[start - 1] == ' ' and (beside or start == 1 or _wide(text, start - 2)):
            start -= 1
        if end < len(text) and text[end] == ' ' and (end + 1 == len(text) or _wide(text, end + 1)):
            end += 1
        # A ref next to its written name only drops out.
        pieces += [text[last:start], '' if beside else f'「{label}」']
        last = end
    if not pieces:
        return text
    pieces.append(text[last:])
    # 「X」（P3） becomes 「X」（「X」） after replacement; keep just one name.
    return re.sub(r'「([^」]+)」\s*[（(]「\1」[）)]', r'「\1」', ''.join(pieces))


# ---------------------------------------------------------------------------
# Gemini declarations

# Explained once in the system prompt instead of in every declaration.
COMMON_PROPERTIES = {
    'reason': {'type': 'string', 'maxLength': 60},
    'todo': {'type': 'integer', 'minimum': 0, 'maximum': 7},
}
KEEP = {'type', 'properties', 'required', 'items', 'enum', 'anyOf', 'description', 'minimum', 'maximum',
        'exclusiveMinimum', 'exclusiveMaximum', 'minLength', 'maxLength', 'minItems', 'maxItems',
        'additionalProperties', 'format'}


def _compact(schema: Any, defs: dict) -> Any:
    if isinstance(schema, list):
        return [_compact(item, defs) for item in schema]
    if not isinstance(schema, dict):
        return schema
    if '$ref' in schema:
        target = defs[schema['$ref'].split('/')[-1]]
        merged = {**target, **{key: value for key, value in schema.items() if key != '$ref'}}
        return _compact(merged, defs)
    if 'oneOf' in schema and 'anyOf' not in schema:
        schema = {**schema, 'anyOf': schema['oneOf']}
    out = {}
    for key, value in schema.items():
        if key == 'const':
            out['enum'] = [value]
        elif key == 'properties':
            out[key] = {name: _compact(item, defs) for name, item in value.items()}
        elif key in ('items', 'anyOf', 'additionalProperties') and not isinstance(value, bool):
            out[key] = _compact(value, defs)
        elif key == 'maxItems' and isinstance(value, int) and value > 16:
            # Large array bounds blow up Gemini's constrained decoding (HTTP 400);
            # pydantic still enforces the limit when the call is validated.
            continue
        elif key in KEEP:
            out[key] = value
    if 'enum' in out and 'type' not in out and out['enum']:
        sample = out['enum'][0]
        out['type'] = ('boolean' if isinstance(sample, bool) else 'integer' if isinstance(sample, int)
                       else 'number' if isinstance(sample, float) else 'string')
    # Optional fields: anyOf [X, null] becomes X; omitting the field means null.
    if 'anyOf' in out:
        options = [item for item in out['anyOf'] if item.get('type') != 'null']
        if len(options) == 1 and len(out['anyOf']) == 2:
            single = dict(options[0])
            if 'description' in out:
                single['description'] = out['description']
            out = single
    return out


def parameters_schema(item: Tool) -> dict:
    raw = item.args.model_json_schema()
    defs = raw.get('$defs', {})
    schema = _compact({key: value for key, value in raw.items() if key != '$defs'}, defs)
    schema['type'] = 'object'
    schema.setdefault('properties', {})
    if item.annotate:
        schema['properties'] = {**COMMON_PROPERTIES, **schema['properties']}
        schema['required'] = ['reason', *[name for name in schema.get('required', []) if name != 'reason']]
    if item.schema_patch:
        schema = item.schema_patch(copy.deepcopy(schema))
    if not schema.get('required'):
        schema.pop('required', None)
    return schema


_DECLARATIONS: list[dict] | None = None


def declarations() -> list[dict]:
    """Stable order and content so the request prefix stays cacheable."""
    global _DECLARATIONS
    if _DECLARATIONS is None:
        _DECLARATIONS = [{'name': item.name, 'description': item.description,
                          'parametersJsonSchema': parameters_schema(item)}
                         for item in sorted(TOOLS.values(), key=lambda tool_item: tool_item.name)]
    return _DECLARATIONS


def catalogue() -> list[dict]:
    return [{'name': item.name, 'title': item.title, 'domain': item.domain, 'risk': item.risk,
             'executor': item.executor, 'page': item.page}
            for item in sorted(TOOLS.values(), key=lambda tool_item: tool_item.name)]


def validate_args(item: Tool, raw: dict) -> tuple[Args, str, int | None]:
    raw = dict(raw or {})
    reason = raw.pop('reason', '') if item.annotate else ''
    todo = raw.pop('todo', None) if item.annotate else None
    reason = reason.strip()[:60] if isinstance(reason, str) else ''
    if not isinstance(todo, int) or isinstance(todo, bool) or not 0 <= todo <= 7:
        todo = None
    return item.args.model_validate(raw), reason, todo


# Common pydantic error types in Traditional Chinese; the step error is shown
# to the user and read by the model, so both get the same short sentence.
ERROR_MESSAGES: dict[str, Callable[[dict], str]] = {
    'less_than_equal': lambda ctx: f'不可大於 {ctx.get("le")}',
    'less_than': lambda ctx: f'必須小於 {ctx.get("lt")}',
    'greater_than_equal': lambda ctx: f'不可小於 {ctx.get("ge")}',
    'greater_than': lambda ctx: f'必須大於 {ctx.get("gt")}',
    'string_too_long': lambda ctx: f'最多 {ctx.get("max_length")} 字',
    'string_too_short': lambda ctx: f'至少 {ctx.get("min_length")} 字',
    'too_long': lambda ctx: f'最多 {ctx.get("max_length")} 項',
    'too_short': lambda ctx: f'至少 {ctx.get("min_length")} 項',
    'missing': lambda ctx: '缺少此欄位',
    'extra_forbidden': lambda ctx: '不支援此欄位',
    'literal_error': lambda ctx: f'只能是 {ctx.get("expected")}',
    'enum': lambda ctx: f'只能是 {ctx.get("expected")}',
    'int_parsing': lambda ctx: '必須是整數',
    'int_from_float': lambda ctx: '必須是整數',
    'int_type': lambda ctx: '必須是整數',
    'float_parsing': lambda ctx: '必須是數字',
    'float_type': lambda ctx: '必須是數字',
    'bool_parsing': lambda ctx: '必須是 true 或 false',
    'string_type': lambda ctx: '必須是文字',
    'list_type': lambda ctx: '必須是清單',
    'dict_type': lambda ctx: '必須是物件',
    'model_type': lambda ctx: '必須是物件',
}


def error_text(exc: Exception) -> str:
    if isinstance(exc, HTTPException):
        return str(exc.detail)[:400]
    if hasattr(exc, 'errors') and callable(exc.errors):
        try:
            parts = []
            for error in exc.errors(include_input=False)[:6]:
                translate = ERROR_MESSAGES.get(error.get('type', ''))
                message = (translate(error.get('ctx') or {}) if translate
                           else re.sub(r'^(Value|Assertion) error, ', '', str(error['msg'])))
                location = '.'.join(str(loc) for loc in error['loc'])
                parts.append(f'{location} {message}' if location else message)
            return '參數不正確：' + '；'.join(parts)
        except Exception:
            pass
    return str(exc)[:400] or exc.__class__.__name__
