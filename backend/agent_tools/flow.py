"""Model-flow (train/inference) draft editing, executed by the browser on the canvas.

Every tool validates its arguments with the same models the backend uses when
the draft is saved or trained, so the model gets precise errors here instead
of a broken draft. Nodes are addressed by kind: a model flow has one per kind.
"""
from typing import Any, Literal, get_args

from pydantic import Field, ValidationError

from ..contracts import LABELS, NodeData, Rect, TrainingConfig
from ..lifecycle import Rules
from ..workflow_agent import Recipe, explain_flows, flows_for
from . import registry
from .digest import METHOD_NAMES, field_errors, image_membership, num, short, split_label
from .registry import Args, ToolContext, ToolError, tool


MODEL_KINDS = frozenset(get_args(NodeData.model_fields['kind'].annotation))
InsertableKind = Literal['train_input', 'align', 'crop', 'image_adjust', 'denoise', 'grayscale', 'clahe', 'preprocess',
                         'augment_flip', 'augment_rotate', 'augment_color', 'augment_mosaic', 'augment_mixup',
                         'augment_cutmix', 'augment_hsv', 'train_patchcore', 'train_classifier', 'train_detector',
                         'validation', 'publish']
PARAM_KEYS = {
    'align': ('match_threshold',),
    'image_adjust': ('brightness', 'contrast'),
    'denoise': ('blur_kernel',),
    'clahe': ('clip_limit', 'tile_grid_size'),
    'augment_flip': ('augment_probability', 'flip_axis'),
    'augment_rotate': ('augment_probability', 'rotation_angle'),
    'augment_color': ('augment_probability', 'augment_brightness', 'augment_contrast'),
    'augment_mosaic': ('augment_probability',),
    'augment_mixup': ('augment_probability',),
    'augment_cutmix': ('augment_probability',),
    'augment_hsv': ('augment_probability', 'hsv_h', 'hsv_s', 'hsv_v'),
}
PARAMS_HELP = '只填要改的鍵；鍵與範圍同 flow.apply_recipe 的 processing／augmentations，align 用 match_threshold 0–1'
RECIPE_ERRORS = {
    'each image processing operation can appear only once': '每種影像處理只能出現一次',
    'class_names and expected_count are detector settings only': 'class_names 與 expected_count 只適用於 detector',
    'question ids must be unique': '問題識別碼不可重複',
    'augmentation kinds must be unique': '每種資料擴增只能出現一次',
    'augmentation requires a suitable supervised task assessment':
        '資料擴增只適用於分類／偵測，且 augmentation_assessment.status 必須是 suitable',
    'YOLO augmentation requires detector training': 'Mosaic／MixUp／CutMix／HSV 只適用於 detector',
    'orientation-sensitive or unknown tasks must not flip or rotate':
        '方向是否影響判定未確認，不可翻轉／旋轉（需 orientation_invariant=true）',
    'color or subtle appearance inspection must not use color augmentation':
        '色彩或細微外觀檢查不可用色彩擴增（需 color_invariant=true 且 fine_detail_sensitive=false）',
    'mixing is unsafe for fine defects, fixed counts or unconfirmed layouts':
        '細微瑕疵、固定數量或未確認布局不可用拼接／混合擴增',
    'blur_kernel must be odd': 'blur_kernel 必須是奇數',
    'class names must be unique': '類別名稱不可重複',
    'class names must not be blank or contain control characters': '類別名稱不可空白',
    'augmentation needs a task-specific reason': '每個資料擴增都需要具體理由',
    'text must not be blank': '文字不可空白',
}


def node_name(kind: str) -> str:
    return LABELS.get(kind, kind)


def check_kind(kind: str) -> str:
    kind = (kind or '').strip()
    if kind not in MODEL_KINDS:
        raise ToolError(f'流程裡沒有「{short(kind, 30)}」這種節點。',
                        hint='請使用 kind 名稱，例如 clahe、crop、preprocess、train_patchcore、validation；'
                             '可用 ui.read_view 查看目前流程。')
    return kind


def check_params(kind: str, params: dict | None) -> dict:
    """Validate a partial NodeData update; only the provided keys are forwarded."""
    params = dict(params or {})
    if kind == 'preprocess' and params:
        raise ToolError('模型輸入尺寸要在訓練設定調整，前處理節點會自動同步。', hint='用 training.set_config 的 size。')
    allowed = PARAM_KEYS.get(kind, ())
    unknown = sorted(set(params) - set(allowed))
    if unknown:
        raise ToolError(f'「{node_name(kind)}」沒有參數 {"、".join(unknown)}。',
                        hint=f'可用：{"、".join(allowed)}。' if allowed else '此節點沒有可調參數。')
    try:
        data = NodeData.model_validate({'kind': kind, **params})
    except ValidationError as exc:
        raise field_errors(exc, f'「{node_name(kind)}」參數不正確') from exc
    return {key: getattr(data, key) for key in params}


def _params_text(params: dict | None) -> str:
    return '、'.join(f'{key} {num(value) if isinstance(value, float) else value}'
                    for key, value in list((params or {}).items())[:3])


# ---------------------------------------------------------------------------
# Whole-flow recipe

def _flatten(variants: list) -> dict:
    """One object schema for a tagged union: kind enum plus every variant field."""
    kinds, properties, required = [], {}, None
    for variant in variants:
        fields = variant.get('properties', {})
        kinds += fields.get('kind', {}).get('enum', [])
        for name, value in fields.items():
            if name != 'kind':
                properties.setdefault(name, value)
        names = set(variant.get('required', [])) - {'kind'}
        required = names if required is None else required & names
    return {'type': 'object', 'properties': {'kind': {'type': 'string', 'enum': kinds}, **properties},
            'required': ['kind', *sorted(required or ())]}


def strip_lengths(value):
    """Drop string/array length bounds from a nested schema; validation still enforces them."""
    if isinstance(value, dict):
        return {key: strip_lengths(item) for key, item in value.items()
                if key not in ('minLength', 'maxLength', 'minItems', 'maxItems')}
    if isinstance(value, list):
        return [strip_lengths(item) for item in value]
    return value


def _recipe_schema(schema: dict) -> dict:
    raw = Recipe.model_json_schema()
    recipe = registry._compact({key: value for key, value in raw.items() if key != '$defs'}, raw.get('$defs', {}))
    properties = recipe['properties']
    for name in ('project_name', 'questions', 'observations'):
        properties.pop(name, None)
    for name in ('augmentations', 'processing'):
        items = properties[name].get('items', {})
        if 'anyOf' in items:
            properties[name]['items'] = _flatten(items['anyOf'])
    notes = {'flow_explanation': '可省略；1–3 句說明理由', 'processing': '沒有明確需要就省略',
             'augmentations': '預設省略', 'normal_classes': 'classifier 合格類別',
             'class_names': 'detector 篩選類別，空＝全部', 'expected_count': 'detector：-1＝有物件即 NG'}
    for name, note in notes.items():
        if name in properties:
            properties[name]['description'] = note
    recipe['required'] = [name for name in recipe.get('required', []) if name in properties]
    schema['properties']['recipe'] = strip_lengths(recipe)
    return schema


def _recipe_error(exc: ValidationError) -> ToolError:
    parts = []
    for error in exc.errors(include_input=False)[:5]:
        message = str(error.get('msg', '')).removeprefix('Value error, ')
        message = RECIPE_ERRORS.get(message, message)
        location = '.'.join(str(part) for part in error.get('loc', ()))
        parts.append(f'{location}: {message}' if location else message)
    return ToolError('流程配方不正確：' + '；'.join(parts))


class RecipeArgs(Args):
    recipe: dict[str, Any]


def _describe_recipe(args: RecipeArgs) -> str:
    method = METHOD_NAMES.get(args.recipe.get('method'))
    text = f'建立「{method}」訓練與檢測流程' if method else '建立訓練與檢測流程'
    steps = [node_name(item.get('kind')) for item in args.recipe.get('processing') or [] if isinstance(item, dict)]
    return text + (f'・加入{"、".join(steps[:3])}' if steps else '')


@tool('flow.apply_recipe', title='套用流程配方', domain='flow', risk='R1', executor='client', args=RecipeArgs,
      page='flow.models', schema_patch=_recipe_schema,
      description='一次產生整個訓練＋檢測流程草稿（逐一顯示節點，不保存）。',
      describe=_describe_recipe)
def apply_recipe(ctx: ToolContext, args: RecipeArgs):
    project = ctx.api.load_project(ctx.require_project())
    raw = dict(args.recipe)
    # Open questions go through ask_user; the project name is the current one.
    raw['questions'] = []
    raw.setdefault('project_name', project.name)
    try:
        recipe = Recipe.model_validate(raw, strict=False)
    except ValidationError as exc:
        raise _recipe_error(exc) from exc
    flows = flows_for(recipe)
    return {'method': recipe.method, 'train_workflow': flows['train'].model_dump(),
            'inference_workflow': flows['inference'].model_dump(), 'summary': recipe.summary,
            'flow_explanation': recipe.flow_explanation.strip() or recipe.summary,
            'explanations': explain_flows(recipe, flows), 'warnings': recipe.warnings}


# ---------------------------------------------------------------------------
# Single-node edits

class AddNodeArgs(Args):
    kind: InsertableKind
    params: dict[str, Any] | None = Field(default=None, description=PARAMS_HELP)


@tool('flow.add_node', title='加入節點', domain='flow', risk='R1', executor='client', args=AddNodeArgs,
      page='flow.models', anchor=lambda args: f'palette:{args.kind}',
      description='在訓練流程依順序插入節點並自動接線。',
      describe=lambda args: f'在訓練流程加入「{node_name(args.kind)}」'
      + (f'（{_params_text(args.params)}）' if args.params else ''))
def add_node(ctx: ToolContext, args: AddNodeArgs):
    return {'kind': args.kind, 'params': check_params(args.kind, args.params)}


class KindArgs(Args):
    kind: str


@tool('flow.remove_node', title='移除節點', domain='flow', risk='R1', executor='client', args=KindArgs,
      page='flow.models', description='移除節點，前後自動接回。',
      describe=lambda args: f'移除「{node_name(args.kind)}」節點')
def remove_node(ctx: ToolContext, args: KindArgs):
    return {'kind': check_kind(args.kind)}


class SetParamsArgs(Args):
    kind: str
    params: dict[str, Any] = Field(description='鍵與範圍同 flow.add_node')


@tool('flow.set_params', title='調整節點參數', domain='flow', risk='R1', executor='client', args=SetParamsArgs,
      page='flow.models', description='修改節點參數，畫布顯示前後差異。',
      describe=lambda args: f'調整「{node_name(args.kind)}」：{_params_text(args.params)}')
def set_params(ctx: ToolContext, args: SetParamsArgs):
    kind = check_kind(args.kind)
    if not args.params:
        raise ToolError('沒有提供要修改的參數。', hint='在 params 提供至少一個要修改的鍵。')
    return {'kind': kind, 'params': check_params(kind, args.params)}


class RegionArgs(Args):
    target: Literal['roi', 'template_roi'] = Field(description='roi＝ROI 裁切；template_roi＝定位模板')
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)


@tool('flow.set_region', title='框選區域', domain='flow', risk='R1', executor='client', args=RegionArgs,
      page='flow.models', description='設定 ROI 或定位模板範圍：左上角 x,y 與寬高，0–1，x＋w、y＋h≤1。',
      describe=lambda args: ('設定 ROI 檢查範圍' if args.target == 'roi' else '設定定位模板範圍')
      + f'（{round(args.w * 100)}%×{round(args.h * 100)}%）')
def set_region(ctx: ToolContext, args: RegionArgs):
    try:
        rect = Rect(x=args.x, y=args.y, w=args.w, h=args.h)
    except ValidationError as exc:
        raise ToolError('區域超出影像：x＋w 與 y＋h 都不可超過 1。') from exc
    return {'target': args.target, 'rect': {key: round(getattr(rect, key), 4) for key in ('x', 'y', 'w', 'h')}}


class EdgeArgs(Args):
    source: str = Field(description='上游 kind')
    target: str = Field(description='下游 kind')


def _edge(args: EdgeArgs) -> dict:
    source, target = check_kind(args.source), check_kind(args.target)
    if source == target:
        raise ToolError('連線的兩端必須是不同節點。')
    return {'source': source, 'target': target}


@tool('flow.connect', title='連接節點', domain='flow', risk='R1', executor='client', args=EdgeArgs,
      page='flow.models', description='連接兩個節點（流程須保持單一路徑）。',
      describe=lambda args: f'連接「{node_name(args.source)}」→「{node_name(args.target)}」')
def connect(ctx: ToolContext, args: EdgeArgs):
    return _edge(args)


@tool('flow.disconnect', title='拆開連線', domain='flow', risk='R1', executor='client', args=EdgeArgs,
      page='flow.models', description='移除兩個節點之間的連線。',
      describe=lambda args: f'拆開「{node_name(args.source)}」→「{node_name(args.target)}」')
def disconnect(ctx: ToolContext, args: EdgeArgs):
    return _edge(args)


class NoArgs(Args):
    pass


@tool('flow.validate', title='檢查接線', domain='flow', risk='R0', executor='client', args=NoArgs,
      page='flow.models', anchor=lambda args: 'flow.validate',
      description='檢查模型流程草稿，回傳錯誤。',
      describe=lambda args: '檢查流程接線')
def validate(ctx: ToolContext, args: NoArgs):
    return {}


@tool('flow.undo', title='復原', domain='flow', risk='R1', executor='client', args=NoArgs,
      page='flow.models', anchor=lambda args: 'flow.undo',
      description='復原上一個模型流程變更。', describe=lambda args: '復原上一個流程變更')
def undo(ctx: ToolContext, args: NoArgs):
    return {}


@tool('flow.select_node', title='選取節點', domain='flow', risk='R1', executor='client', args=KindArgs,
      page='flow.models', description='選取節點並顯示其操作面板（訓練、校準、發布等）。',
      describe=lambda args: f'選取「{node_name(args.kind)}」節點')
def select_node(ctx: ToolContext, args: KindArgs):
    return {'kind': check_kind(args.kind)}


class ImagesArgs(Args):
    split: Literal['train', 'test', 'calibration']
    images: list[str] = Field(min_length=1, max_length=500, description='取代該集合的選取')


@tool('flow.set_images', title='設定流程圖片', domain='flow', risk='R1', executor='client', args=ImagesArgs,
      page='flow.models',
      description='設定訓練／校準／測試集使用的圖片（草稿）；各集合不可重疊；分類／偵測的訓練資料改用 images.upload 匯入。',
      describe=lambda args: f'設定{split_label(args.split)}圖片（{len(args.images)} 張）')
def set_images(ctx: ToolContext, args: ImagesArgs):
    pid = ctx.require_project()
    project = ctx.api.load_project(pid)
    if args.split == 'train' and project.method in ('classifier', 'detector'):
        # Their training reads the imported dataset, never the project's image sets.
        raise ToolError('分類／偵測模型的訓練資料來自訓練節點匯入的資料集，不是專案圖片。',
                        hint='請交棒 images.upload（split=train）匯入訓練資料集。')
    ids = ctx.resolve_many('image', args.images)
    available = {image['id'] for image in ctx.api.list_images(pid)}
    removed = [value for value, identifier in zip(args.images, ids) if identifier not in available]
    if removed:
        raise ToolError(f'{"、".join(removed[:6])} 已從專案移除。', hint='請改選其他圖片。')
    # Train and calibration share the workspace the draft edits; the browser checks those
    # against the live draft. The other workspace is only in the saved project.
    others = ('test',) if args.split in ('train', 'calibration') else ('train', 'calibration')
    membership = image_membership(project)
    for split in others:
        _, selected = membership[split]
        overlap = [value for value, identifier in zip(args.images, ids) if identifier in selected]
        if overlap:
            raise ToolError(f'{"、".join(overlap[:6])} 已選為{split_label(split)}圖片；訓練、校準與測試圖片必須分開。',
                            hint='請改選其他圖片。')
    return {'split': args.split, 'image_ids': ids}


# ---------------------------------------------------------------------------
# Training configuration and calibration rules (training panel drafts)

class TrainingArgs(Args):
    epochs: int | None = Field(default=None, ge=1, le=1000)
    batch: int | None = Field(default=None, ge=1, le=256)
    size: int | None = Field(default=None, ge=64, le=1024, description='32 的倍數；PatchCore ≤512')
    learning_rate: float | None = Field(default=None, gt=0, le=1)
    patience: int | None = Field(default=None, ge=0, le=1000)
    train_ratio: float | None = Field(default=None, ge=.05, le=.95)
    coreset_ratio: float | None = Field(default=None, gt=0, le=1, description='PatchCore')
    max_vectors: int | None = Field(default=None, ge=1, le=50000, description='PatchCore')
    seed: int | None = Field(default=None, ge=0)


TRAINING_FIELDS = ('epochs', 'batch', 'size', 'learning_rate', 'patience', 'train_ratio', 'coreset_ratio',
                   'max_vectors', 'seed')


def _patch(args, fields) -> dict:
    return {key: getattr(args, key) for key in fields if getattr(args, key) is not None}


@tool('training.set_config', title='訓練設定', domain='training', risk='R1', executor='client', args=TrainingArgs,
      page='flow.models',
      anchor=lambda args: next((f'training.field.{key}' for key in TRAINING_FIELDS
                                if getattr(args, key) is not None), None),
      description='修改訓練設定草稿（只填要改的欄位）。',
      describe=lambda args: '調整訓練設定：' + _params_text(_patch(args, TRAINING_FIELDS)))
def set_config(ctx: ToolContext, args: TrainingArgs):
    patch = _patch(args, TRAINING_FIELDS)
    if not patch:
        raise ToolError('請至少提供一個要修改的訓練設定。')
    project = ctx.api.load_project(ctx.require_project())
    method = project.method if project.method != 'pixel_compare' else 'patchcore'
    current = (project.workspaces.get(f'{method}:train') or project).training
    try:
        TrainingConfig.model_validate({**current.model_dump(), **patch})
    except ValidationError as exc:
        raise field_errors(exc, '訓練設定不正確') from exc
    if method == 'patchcore' and patch.get('size', 0) > 512:
        raise ToolError('PatchCore 的輸入尺寸上限是 512，請改用 512 以下且為 32 倍數的值。')
    return {'patch': patch}


class RulesArgs(Args):
    threshold: float | None = Field(default=None, ge=0, description='PatchCore')
    pixel_threshold: float | None = Field(default=None, ge=0, description='PatchCore')
    min_area: int | None = Field(default=None, ge=1, description='PatchCore')
    confidence: float | None = Field(default=None, ge=0, le=1, description='分類／偵測')


RULE_FIELDS = ('threshold', 'pixel_threshold', 'min_area', 'confidence')


@tool('calibration.set_rules', title='判定規則', domain='training', risk='R1', executor='client', args=RulesArgs,
      page='flow.models',
      anchor=lambda args: 'calibration.confidence' if args.confidence is not None else 'calibration.threshold',
      description='把門檻／信心套到校準區草稿（即時重算，不保存）。',
      describe=lambda args: '調整判定規則：' + _params_text(_patch(args, RULE_FIELDS)))
def set_rules(ctx: ToolContext, args: RulesArgs):
    patch = _patch(args, RULE_FIELDS)
    if not patch:
        raise ToolError('請至少提供一個要修改的判定規則。')
    try:
        Rules.model_validate(patch)
    except ValidationError as exc:
        raise field_errors(exc, '判定規則不正確') from exc
    return {'patch': patch}
