"""Application pipeline drafts, executed by the browser on the application canvas.

Model references (v#, a#) and custom-node references are resolved here
against the project's verified catalog; node references (node id, unique
kind or kind#n) are resolved by the browser, which owns the draft graph.
"""
import json
import re
import threading
import time
from typing import Any, Literal

from fastapi import HTTPException
from pydantic import Field, model_validator

from .. import application_agent
from ..application_nodes import standard_definitions
from ..custom_nodes import list_definitions
from ..custom_runner import params_with_defaults, pixel_params
from ..pipeline_runtime import NATIVE_PARAMS, detection_roi, number
from .digest import clean_error, quote, ref, short
from .flow import strip_lengths
from .registry import Args, ToolContext, ToolError, ToolResult, tool


KINDS = ('input', 'detection_roi', 'detector', 'tracker', 'object_crop', 'preprocess', 'classifier', 'custom_logic',
         'result')
PipelineKind = Literal['input', 'detection_roi', 'detector', 'tracker', 'object_crop', 'preprocess', 'classifier',
                       'custom_logic', 'result']
KIND_NAMES = {'input': '影像輸入', 'detection_roi': '檢測 ROI', 'detector': '物件偵測', 'tracker': '物件追蹤',
              'object_crop': '逐件裁切', 'preprocess': '模型前處理', 'classifier': '分類模型',
              'custom_logic': '自訂節點', 'result': '結果輸出'}
NODE_REF = re.compile(r'^[A-Za-z0-9_-]{1,128}(#[1-9]\d{0,2})?$')
CUSTOM_REF = re.compile(r'^(cn\d{1,4}|[A-Za-z0-9_-]{1,128})(@[1-9]\d{0,4})?$')
PARAMS_HELP = '只填要改的鍵，null＝恢復預設；內建參數見應用流程規則，自訂節點依 pipeline.catalog 的 params'
CATALOG_NODES = 12
_CATALOG: dict[tuple, tuple[float, dict]] = {}
_CATALOG_LOCK = threading.Lock()
_BUNDLED = frozenset(item['id'] for item in standard_definitions())


# ---------------------------------------------------------------------------
# Catalog and references

def _catalog_key(api, pid: str) -> tuple:
    with api.db() as connection:
        revision = connection.execute("SELECT json_extract(body,'$.revision') AS revision FROM projects WHERE id=?",
                                      (pid,)).fetchone()
        parts = [pid, revision['revision'] if revision else None]
        for table in ('artifacts', 'versions'):
            row = connection.execute(f'SELECT COUNT(*) AS n, IFNULL(MAX(rowid),0) AS m FROM {table} WHERE project_id=?',
                                     (pid,)).fetchone()
            parts += [row['n'], row['m']]
        row = connection.execute('SELECT COUNT(*) AS n, IFNULL(MAX(rowid),0) AS m FROM custom_node_versions').fetchone()
        parts += [row['n'], row['m']]
    return tuple(parts)


def catalog(api, pid: str) -> dict:
    """application_agent.catalog (it verifies model files) cached per project state."""
    key = _catalog_key(api, pid)
    with _CATALOG_LOCK:
        cached = _CATALOG.get(key)
        if cached and time.time() - cached[0] < 300:
            return cached[1]
    try:
        value = application_agent.catalog(api, pid)
    except (OSError, RuntimeError) as exc:
        raise ToolError(f'無法讀取模型目錄：{clean_error(exc)}') from exc
    with _CATALOG_LOCK:
        if len(_CATALOG) >= 8:
            _CATALOG.pop(next(iter(_CATALOG)))
        _CATALOG[key] = (time.time(), value)
    return value


def custom_aliases(api) -> dict[str, str]:
    """Custom node id → reference: bundled ids stay readable, user nodes become cn#."""
    with api.db() as connection:
        rows = connection.execute('SELECT id, MIN(rowid) AS first FROM custom_node_versions '
                                  'GROUP BY id ORDER BY first').fetchall()
    aliases, count = {}, 0
    for row in rows:
        if row['id'] in _BUNDLED:
            aliases[row['id']] = row['id']
        else:
            count += 1
            aliases[row['id']] = f'cn{count}'
    return aliases


def resolve_custom(api, value: str) -> dict:
    """Latest (or @version) saved definition for a custom node reference."""
    text = (value or '').strip()
    match = CUSTOM_REF.match(text)
    if not match:
        raise ToolError(f'自訂節點參照「{short(text, 30)}」格式不正確。', hint='請用 pipeline.catalog 的 id（可加 @版本）。')
    aliases = custom_aliases(api)
    identifier = next((key for key, alias in aliases.items() if alias == match[1]), match[1])
    versions = {item['id']: item for item in list_definitions(api)}
    if identifier not in versions:
        raise ToolError(f'找不到自訂節點「{short(match[1], 30)}」。', hint='請先用 pipeline.catalog 查看可用節點。')
    definition = versions[identifier]
    if match[2]:
        from ..custom_nodes import get_definition
        try:
            definition = get_definition(api, identifier, int(match[2][1:]))
        except HTTPException as exc:
            raise ToolError(f'自訂節點 {match[1]} 沒有版本 {match[2][1:]}。') from exc
    return definition


def _bound_model(ctx: ToolContext, kind: str | None, version=None, artifact=None) -> dict:
    """Verified version/artifact ids from the catalog (only usable models are listed there)."""
    pid = ctx.require_project()
    book = catalog(ctx.api, pid)
    if version:
        version_id = ctx.resolve('version', version)
        entry = next((item for item in book.get('published_versions', []) if item['id'] == version_id), None)
        if entry is None:
            reason = next((item.get('reason') for item in book.get('unavailable_versions', [])
                           if item['id'] == version_id), None)
            raise ToolError(f'{version} 不能用在應用流程：' + (clean_error(reason, 60) if reason
                            else '只有可用的物件偵測／分類版本可以綁定。'))
        if kind and entry['method'] != kind:
            raise ToolError(f'{version} 是 {entry["method"]} 版本，不能綁定到 {kind} 節點。')
        return {'version_id': version_id, 'artifact_id': entry['artifact_id'], 'method': entry['method']}
    artifact_id = ctx.resolve('artifact', artifact)
    entry = next((item for item in book.get('models', []) if item['id'] == artifact_id), None)
    if entry is None:
        raise ToolError(f'{artifact} 不能用在應用流程：只有可用的物件偵測／分類模型可以綁定。')
    if kind and entry['method'] != kind:
        raise ToolError(f'{artifact} 是 {entry["method"]} 模型，不能綁定到 {kind} 節點。')
    return {'version_id': None, 'artifact_id': artifact_id, 'method': entry['method']}


def check_node(value: str) -> str:
    text = (value or '').strip()
    if not NODE_REF.match(text):
        raise ToolError(f'節點參照「{short(text, 30)}」格式不正確。', hint='請用節點 id、唯一的 kind 或 kind#n。')
    return text


def node_kind(ctx: ToolContext, node: str) -> str | None:
    """Kind of a node reference when it can be known without the browser draft."""
    base = node.split('#')[0]
    if base in KINDS:
        return base
    for item in (ctx.view.get('pipeline') or {}).get('nodes') or []:
        if isinstance(item, dict) and item.get('ref') == node and item.get('kind') in KINDS:
            return item['kind']
    return None


def _line(value) -> bool:
    return isinstance(value, dict) and {'x1', 'y1', 'x2', 'y2'} <= set(value)


def check_params(kind: str | None, params: dict | None, definition: dict | None = None) -> dict:
    """Validate the provided parameters; null values are forwarded so the browser resets them to defaults."""
    params = dict(params or {})
    values = {name: value for name, value in params.items() if value is not None}
    try:
        if definition is not None:
            schema = definition.get('params_schema') or {}
            pixel_params(params_with_defaults(values, schema), schema, {'width': 1, 'height': 1})
        elif kind in NATIVE_PARAMS:
            unknown = sorted(set(params) - NATIVE_PARAMS[kind])
            if unknown:
                allowed = '、'.join(sorted(NATIVE_PARAMS[kind])) or '無'
                raise ToolError(f'{KIND_NAMES.get(kind, kind)}節點沒有參數 {"、".join(unknown)}。', hint=f'可用：{allowed}。')
            for name in ('class_agnostic_nms', 'class_agnostic'):
                if name in values and not isinstance(values[name], bool):
                    raise ToolError(f'{name} 必須是 true 或 false。')
            ranges = {'confidence': (.25, 0, 1, False), 'iou': (.7, 0, 1, False), 'max_missed': (8, 0, 300, True),
                      'iou_threshold': (.1, 0, 1, False), 'max_distance': (.15, 0, 1, False),
                      'padding': (0, 0, 1, False), 'size': (224, 16, 2048, True)}
            for name, (default, low, high, integer) in ranges.items():
                if name in values:
                    number(values, name, default, low, high, integer=integer)
            if 'roi' in values:
                detection_roi(values)
        else:
            if 'roi' in values:
                detection_roi(values)
            for name, value in values.items():
                if _line(value):
                    coordinates = [value[axis] for axis in ('x1', 'y1', 'x2', 'y2')]
                    if any(isinstance(item, bool) or not isinstance(item, (int, float)) or not 0 <= item <= 1
                           for item in coordinates):
                        raise ToolError(f'{name} 的端點必須是 0–1 的正規化座標。')
                    if coordinates[:2] == coordinates[2:]:
                        raise ToolError(f'{name} 的線段不能為零長度。')
    except ValueError as exc:
        raise ToolError(f'參數不正確：{clean_error(exc, 120)}') from exc
    json.dumps(params, allow_nan=False)
    return params


# ---------------------------------------------------------------------------
# Server tools

class NoArgs(Args):
    pass


@tool('pipeline.catalog', title='模型與節點目錄', domain='pipeline', risk='R0', executor='server', args=NoArgs,
      description='列出可綁定的模型／版本（含類別）與自訂節點（參數、需要／提供的能力）。',
      describe=lambda args: '查看可用的模型、版本與自訂節點')
def pipeline_catalog(ctx: ToolContext, args: NoArgs):
    book = catalog(ctx.api, ctx.require_project())
    models = [{'ref': ref(ctx, 'artifact', item['id']), 'method': item['method'],
               'classes': [short(name, 20) for name in (item.get('class_names') or [])[:10]]}
              for item in book.get('models', [])[:10]]
    versions = [{'ref': ref(ctx, 'version', item['id']), 'name': short(item.get('name'), 30), 'method': item['method'],
                 'classes': [short(name, 20) for name in (item.get('class_names') or [])[:10]]}
                for item in book.get('published_versions', [])[:10]]
    unavailable = [value for value in (
        [ref(ctx, 'artifact', item['id']) for item in book.get('unavailable_models', [])]
        + [ref(ctx, 'version', item['id']) for item in book.get('unavailable_versions', [])]) if value]
    aliases = custom_aliases(ctx.api)
    # The bundled counting/crossing/decision nodes come first; the rest are the newest user nodes.
    custom = book.get('custom_nodes', [])
    custom = ([item for item in custom if item['id'] in _BUNDLED]
              + [item for item in custom if item['id'] not in _BUNDLED])
    nodes = []
    for item in custom[:CATALOG_NODES]:
        requirements = item.get('requirements') or {}
        node = {'id': aliases.get(item['id'], item['id']), 'version': item.get('version'),
                'name': short(item.get('name'), 24), 'description': short(item.get('description'), 90),
                'params': list(((item.get('params_schema') or {}).get('properties') or {}))[:8]}
        if requirements.get('requires'):
            node['needs'] = requirements['requires']
        if requirements.get('provides'):
            node['gives'] = requirements['provides']
        nodes.append(node)
    data = {'models': models, 'versions': versions, 'custom_nodes': nodes}
    if len(custom) > len(nodes):
        # Older user nodes are left out; their cn# refs still resolve.
        data['custom_total'] = len(custom)
    if unavailable:
        data['unavailable'] = unavailable
    summary = f'{len(versions)} 個可用版本、{len(models)} 個模型、{len(nodes)} 個自訂節點'
    return ToolResult(summary=summary, data=data)


# ---------------------------------------------------------------------------
# Whole-pipeline recipe

def _recipe_schema(schema: dict) -> dict:
    recipe = schema['properties']['recipe']
    node = recipe['properties']['nodes']['items']
    for name in ('position', 'type'):
        node['properties'].pop(name, None)
    node['required'] = [name for name in node.get('required', []) if name in node['properties']]
    data = node['properties']['data']['properties']
    notes = {'version_id': 'v#（優先）', 'artifact_id': 'a#', 'definition_id': '自訂節點 id'}
    for name, note in notes.items():
        if name in data:
            data[name]['description'] = note
    schema['properties']['recipe'] = strip_lengths(recipe)
    return schema


class PipelineRecipeArgs(Args):
    recipe: application_agent.ApplicationRecipe


@tool('pipeline.apply_recipe', title='套用應用配方', domain='pipeline', risk='R1', executor='client',
      args=PipelineRecipeArgs, page='flow.application', schema_patch=_recipe_schema,
      description='一次產生整個應用流程草稿（逐一顯示節點，不保存）。',
      describe=lambda args: f'建立應用流程{quote(args.recipe.name, 20)}（{len(args.recipe.nodes)} 個節點）')
def apply_recipe(ctx: ToolContext, args: PipelineRecipeArgs):
    pid = ctx.require_project()
    recipe = args.recipe.model_copy(deep=True)
    for node in recipe.nodes:
        data = node.data
        if data.version_id:
            data.version_id = ctx.resolve('version', data.version_id)
        if data.artifact_id:
            data.artifact_id = ctx.resolve('artifact', data.artifact_id)
        if data.definition_id:
            definition = resolve_custom(ctx.api, data.definition_id)
            data.definition_id = definition['id']
            data.definition_version = data.definition_version or definition['version']
    plan = application_agent.validated_plan(ctx.api, recipe, catalog(ctx.api, pid))
    return {'plan': plan}


# ---------------------------------------------------------------------------
# Single-node edits

class AddNodeArgs(Args):
    kind: PipelineKind
    definition: str | None = Field(default=None, description='custom_logic 的自訂節點 id')
    after: str | None = Field(default=None, description='接在此節點後並自動接線')
    params: dict[str, Any] | None = Field(default=None, description=PARAMS_HELP)


def _describe_add(args: AddNodeArgs, ctx: ToolContext) -> str:
    if args.kind != 'custom_logic':
        name = KIND_NAMES[args.kind]
    else:
        # Bundled ids are not short refs, so name them here rather than in the timeline pass.
        name = f'自訂節點：{ctx.display("custom", (args.definition or "").split("@")[0])}'.rstrip('：')
    return f'加入「{name}」' + (f'，接在 {args.after} 之後' if args.after else '')


@tool('pipeline.add_node', title='加入應用節點', domain='pipeline', risk='R1', executor='client', args=AddNodeArgs,
      page='flow.application', describe=_describe_add,
      anchor=lambda args: f'pipeline.palette.{args.kind}' if args.kind != 'custom_logic' else None,
      description='加入應用節點；偵測／分類節點之後用 pipeline.set_model 綁定模型。')
def add_node(ctx: ToolContext, args: AddNodeArgs):
    command = {'kind': args.kind, 'after': check_node(args.after) if args.after else None}
    if args.kind == 'custom_logic':
        if not args.definition:
            raise ToolError('沒有指定要加入哪個自訂節點。', hint='custom_logic 需要 definition：請填 pipeline.catalog 的自訂節點 id。')
        definition = resolve_custom(ctx.api, args.definition)
        # `definition` carries the resolved real id (cn# aliases exist only here).
        command.update(definition=definition['id'], definition_id=definition['id'],
                       definition_version=definition['version'], label=definition.get('name'),
                       params=check_params(None, args.params, definition))
    else:
        if args.definition:
            raise ToolError('只有自訂節點可以指定節點定義。', hint='只有 kind=custom_logic 可以填 definition。')
        command.update(definition=None, definition_id=None, definition_version=None, label=KIND_NAMES[args.kind],
                       params=check_params(args.kind, args.params))
    return command


class NodeArgs(Args):
    node: str


@tool('pipeline.remove_node', title='移除應用節點', domain='pipeline', risk='R1', executor='client', args=NodeArgs,
      page='flow.application', description='移除應用節點與它的連線。',
      describe=lambda args: f'移除應用節點 {args.node}')
def remove_node(ctx: ToolContext, args: NodeArgs):
    return {'node': check_node(args.node)}


@tool('pipeline.select_node', title='選取應用節點', domain='pipeline', risk='R1', executor='client', args=NodeArgs,
      page='flow.application', description='選取應用節點並顯示設定面板。',
      describe=lambda args: f'選取應用節點 {args.node}')
def select_node(ctx: ToolContext, args: NodeArgs):
    return {'node': check_node(args.node)}


class EdgeArgs(Args):
    source: str
    target: str


def _edge(args: EdgeArgs) -> dict:
    source, target = check_node(args.source), check_node(args.target)
    if source == target:
        raise ToolError('連線的兩端必須是不同節點。')
    return {'source': source, 'target': target}


@tool('pipeline.connect', title='連接應用節點', domain='pipeline', risk='R1', executor='client', args=EdgeArgs,
      page='flow.application', description='連接兩個應用節點（單一路徑）。',
      describe=lambda args: f'連接 {args.source} → {args.target}')
def connect(ctx: ToolContext, args: EdgeArgs):
    return _edge(args)


@tool('pipeline.disconnect', title='拆開應用連線', domain='pipeline', risk='R1', executor='client', args=EdgeArgs,
      page='flow.application', description='移除兩個應用節點之間的連線。',
      describe=lambda args: f'拆開 {args.source} → {args.target}')
def disconnect(ctx: ToolContext, args: EdgeArgs):
    return _edge(args)


class ParamsArgs(Args):
    node: str
    params: dict[str, Any] = Field(description=PARAMS_HELP)


def _params_text(params: dict) -> str:
    parts = []
    for key, value in list(params.items())[:3]:
        if isinstance(value, dict):
            parts.append(f'{key} 範圍' if 'w' in value else f'{key} 位置')
        else:
            parts.append(f'{key} {value}')
    return '、'.join(parts)


@tool('pipeline.set_params', title='調整應用參數', domain='pipeline', risk='R1', executor='client', args=ParamsArgs,
      page='flow.application', description='修改應用節點參數（ROI、計數線、門檻等）。',
      describe=lambda args: f'調整 {args.node}：{_params_text(args.params)}')
def set_params(ctx: ToolContext, args: ParamsArgs):
    node = check_node(args.node)
    if not args.params:
        raise ToolError('沒有提供要修改的參數。', hint='在 params 提供至少一個要修改的鍵（null＝恢復預設）。')
    kind = node_kind(ctx, node)
    # Custom node schemas live in the browser draft; generic ROI/line checks still apply.
    params = check_params(kind if kind != 'custom_logic' else None, args.params)
    return {'node': node, 'params': params}


class ModelArgs(Args):
    node: str
    version: str | None = Field(default=None, description='優先')
    artifact: str | None = Field(default=None, description='僅辨識，無品質規則')

    @model_validator(mode='after')
    def one_model(self):
        if (self.version is None) == (self.artifact is None):
            raise ValueError('version 與 artifact 必須擇一提供')
        return self


@tool('pipeline.set_model', title='綁定模型', domain='pipeline', risk='R1', executor='client', args=ModelArgs,
      page='flow.application', anchor=lambda args: 'pipeline.model-select',
      description='為偵測／分類節點綁定版本（或模型產物）。',
      describe=lambda args: f'為 {args.node} 綁定 {args.version or args.artifact}')
def set_model(ctx: ToolContext, args: ModelArgs):
    node = check_node(args.node)
    kind = node_kind(ctx, node)
    if kind and kind not in ('detector', 'classifier'):
        raise ToolError(f'{node} 是「{KIND_NAMES[kind]}」節點，不能綁定模型；只有物件偵測與分類模型節點可以。',
                        hint='pipeline.set_model 只用在 detector 與 classifier 節點。')
    return {'node': node, **_bound_model(ctx, kind, args.version, args.artifact)}


class LoadArgs(Args):
    pipeline: str


@tool('pipeline.load', title='載入應用流程', domain='pipeline', risk='R1', executor='client', args=LoadArgs,
      page='flow.application', anchor=lambda args: 'pipeline.select',
      description='把已保存的應用流程載入畫布（有未保存草稿時會被拒絕）。',
      describe=lambda args: f'載入應用流程 {args.pipeline}')
def load(ctx: ToolContext, args: LoadArgs):
    return {'pipeline_id': ctx.resolve('pipeline', args.pipeline)}


class NewArgs(Args):
    name: str | None = Field(default=None, max_length=160)


@tool('pipeline.new', title='新增空白應用', domain='pipeline', risk='R1', executor='client', args=NewArgs,
      page='flow.application', anchor=lambda args: 'pipeline.select',
      description='開始新的空白應用草稿（有未保存草稿時會被拒絕）。',
      describe=lambda args: '開始新的應用流程' + (quote(args.name, 20) if args.name else ''))
def new(ctx: ToolContext, args: NewArgs):
    return {'name': args.name.strip() if args.name and args.name.strip() else None}


@tool('pipeline.validate', title='檢查應用流程', domain='pipeline', risk='R0', executor='client', args=NoArgs,
      page='flow.application',
      description='檢查應用草稿，回傳問題清單。',
      describe=lambda args: '檢查應用流程')
def validate(ctx: ToolContext, args: NoArgs):
    return {}


class DraftArgs(Args):
    request: str = Field(min_length=1, max_length=1200, description='用途、上游資料、判定與輸出（不寫程式）')


@tool('custom_node.draft', title='自訂節點助手', domain='pipeline', risk='R2', executor='client', args=DraftArgs,
      page='flow.application', anchor=lambda args: 'pipeline.create-custom',
      description='開啟自訂節點編輯器，依需求產生新節點並在沙箱執行產生的程式測試（另一次 Gemini 呼叫，token 計入本次任務；不保存）。',
      describe=lambda args: f'請自訂節點助手建立：{short(args.request, 28)}（另一次 Gemini 呼叫）')
def draft(ctx: ToolContext, args: DraftArgs):
    return {'request': args.request.strip()}
