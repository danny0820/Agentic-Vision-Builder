"""Validate Agent-authored application graphs against the workstation catalog.

No application template is selected here: the model proposes every node and
edge. Drafts remain editable and are saved by the existing pipeline endpoint.
"""
import json

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import lifecycle
from .custom_nodes import get_definition, list_definitions
from .custom_runner import params_with_defaults, pixel_params
from .pipeline_runtime import json_copy, validate_graph
from .pipelines import NodeData, Position


class ApplicationNode(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    id: str = Field(min_length=1, max_length=128)
    position: Position = Field(default_factory=lambda: Position(x=0, y=0))
    data: NodeData
    type: str | None = None


class ApplicationEdge(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str = Field(min_length=1, max_length=128)
    source: str = Field(min_length=1, max_length=128)
    target: str = Field(min_length=1, max_length=128)


class ApplicationRecipe(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=160)
    summary: str = Field(min_length=1, max_length=2000)
    nodes: list[ApplicationNode] = Field(min_length=2, max_length=40)
    edges: list[ApplicationEdge] = Field(max_length=80)
    warnings: list[str] = Field(default_factory=list, max_length=12)
    todos: list[str] = Field(default_factory=list, max_length=12)

    @field_validator('name', 'summary')
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError('名稱與說明不可空白')
        return value.strip()

    @field_validator('warnings', 'todos')
    @classmethod
    def bounded_text(cls, values):
        if any(not value.strip() or len(value) > 600 for value in values):
            raise ValueError('說明需為 1 到 600 字')
        return values


def capabilities(definition):
    # Agent-authored nodes predate the bundled library metadata. Keep their
    # tested generation purpose useful when composing them in chat too.
    purpose = definition.get('purpose', definition.get('generation_purpose', 'generic'))
    known = {
        'crossing': {'requires': ['tracking'], 'provides': ['crossed_events']},
        'count': {'requires': ['crossed_events'], 'provides': ['count_metrics']},
        'classification': {'requires': ['classification'], 'provides': ['decisions']},
    }
    requirements = definition.get('requirements', known.get(purpose, {}))
    if not isinstance(requirements, dict) or any(
        not isinstance(requirements.get(key, []), list) or any(
            not isinstance(item, str) for item in requirements.get(key, []))
        for key in ('requires', 'provides')
    ):
        raise ValueError('自訂節點的上游能力說明格式不正確')
    return {'purpose': purpose, 'requirements': requirements}


def draft_context(raw):
    """Incomplete editor graphs are context, never trusted resources or code."""
    if not raw:
        return None
    try:
        value = json_copy(json.loads(raw), limit=120000)
        if not isinstance(value, dict) or len(value.get('nodes', [])) > 40 or len(value.get('edges', [])) > 80:
            raise ValueError('draft size')
        return {'name': str(value.get('name', ''))[:160],
                'nodes': [ApplicationNode.model_validate(node).model_dump(exclude_none=True)
                          for node in value.get('nodes', [])],
                'edges': [ApplicationEdge.model_validate(edge).model_dump()
                          for edge in value.get('edges', [])]}
    except (ValueError, TypeError, RecursionError) as exc:
        raise HTTPException(422, '應用畫布內容格式不正確或超過大小限制') from exc


def catalog(api, pid, current=None):
    if pid is None:
        if current is not None:
            raise HTTPException(422, '請先選擇應用流程所屬專案')
        return None
    project = api.load_project(pid)
    models, unavailable = [], []
    with api.db() as connection:
        artifacts = connection.execute(
            'SELECT body FROM artifacts WHERE project_id=? ORDER BY rowid DESC', (pid,)).fetchall()
    for row in artifacts:
        artifact = json.loads(row['body'])
        if artifact.get('method') not in ('detector', 'classifier') or artifact.get('deleted_at'):
            continue
        item = {'id': artifact['id'], 'method': artifact['method'],
                'class_names': artifact.get('metadata', {}).get('class_names', []),
                'input_size': artifact.get('config', {}).get('size')}
        try:
            lifecycle.artifact_resource(pid, artifact)
        except (ValueError, RuntimeError, HTTPException, OSError):
            unavailable.append({**item, 'reason': '模型權重或來源已變更，不能使用'})
        else:
            models.append(item)
    custom = []
    for definition in list_definitions(api):
        custom.append({**{key: definition[key] for key in (
            'id', 'version', 'name', 'description', 'params_schema') if key in definition},
            **capabilities(definition)})
    result = {'project_id': pid, 'project_name': project.name, 'models': models,
              'unavailable_models': unavailable, 'custom_nodes': custom,
              'current_flow': current}
    try:
        return json_copy(result, limit=240000)
    except ValueError as exc:
        raise HTTPException(422, '專案的模型／節點目錄過大，請整理節點庫後重試') from exc


def validated_plan(api, recipe, context):
    if context is None:
        raise ValueError('建立應用流程前必須先選擇專案；請先回覆操作說明，不要產生 application_recipe')
    graph = json_copy(recipe.model_dump(exclude_none=True))
    order = validate_graph(graph)
    graph['nodes'] = order
    models = {item['id']: item for item in context['models']}
    # Include older versions already present in the editor. Other saved versions
    # are resolved below, but never accepted unless they exist in this library.
    definitions = {item['id'] for item in context['custom_nodes']}
    available = set()
    classifier = None
    todos = list(recipe.todos)
    ready = True
    columns = 3 if len(order) > 4 else len(order)
    for index, node in enumerate(order):
        node['position'] = {'x': 60 + index % columns * 300, 'y': 60 + index // columns * 200}
        node['type'] = 'pipeline'
        data = node['data']
        kind = data['kind']
        if kind == 'detector':
            # A detector replaces the object list; earlier whole-frame
            # classifications no longer describe the newly detected objects.
            available.difference_update({'classification', 'decisions'})
            classifier = None
        supported = {'input': set(), 'result': set(), 'classifier': set(),
                     'detection_roi': {'roi'},
                     'detector': {'confidence', 'iou'},
                     'tracker': {'max_missed', 'iou_threshold', 'max_distance'},
                     'object_crop': {'padding'}, 'preprocess': {'size'}}
        if kind in supported and set(data.get('params', {})) - supported[kind]:
            raise ValueError(f'{kind} 含不支援的參數；請依節點說明設定')
        if kind in ('detector', 'classifier'):
            identifier = data.get('artifact_id')
            if not identifier:
                ready = False
                todos.append(f'請為「{data.get("label") or kind}」選取已訓練的{kind}模型。')
            elif identifier not in models or models[identifier]['method'] != kind:
                raise ValueError(f'{kind} 的 artifact_id 不在此專案可用的同類型模型目錄中')
        elif data.get('artifact_id'):
            raise ValueError('只有 detector／classifier 可綁定模型')
        if kind != 'custom_logic' and (data.get('definition_id') or data.get('definition_version')):
            raise ValueError('只有 custom_logic 可引用自訂定義')
        if kind == 'custom_logic':
            if data.get('definition_id') not in definitions or not data.get('definition_version'):
                raise ValueError('自訂節點必須引用目錄中已保存的 definition_id 與 definition_version')
            try:
                definition = get_definition(api, data['definition_id'], data['definition_version'])
            except HTTPException as exc:
                raise ValueError('自訂節點版本不存在') from exc
            metadata = capabilities(definition)
            requirements = metadata['requirements']
            missing = set(requirements.get('requires', [])) - available
            if missing:
                raise ValueError(f'{definition["name"]} 缺少上游能力：{", ".join(sorted(missing))}')
            data['params'] = params_with_defaults(data.get('params', {}), definition['params_schema'])
            pixel_params(data['params'], definition['params_schema'], {'width': 1, 'height': 1})
            available.update(requirements.get('provides', []))
            data.setdefault('label', definition['name'])
            if metadata['purpose'] == 'classification':
                routes, thresholds = data['params'].get('routes', {}), data['params'].get('thresholds', {})
                if any(not isinstance(route, str) or not route.strip() for route in routes.values()):
                    raise ValueError('分類 routes 的每個類別必須對應非空字串通道')
                if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1
                       for value in thresholds.values()):
                    raise ValueError('分類 thresholds 的每個門檻必須是 0..1 數值')
                if classifier and set(routes) - set(classifier['class_names']):
                    raise ValueError('分類 routes 含模型不存在的類別，請使用 class_names 中的實際名稱')
                if not routes:
                    ready = False
                    todos.append('請設定分類判斷的 routes 類別對照；未配置類別會標示 UNKNOWN／REVIEW。')
        if kind == 'tracker':
            available.add('tracking')
        if kind == 'classifier':
            available.add('classification')
            classifier = models.get(data.get('artifact_id'))
    return {**graph, 'id': api.uid(), 'project_id': context['project_id'],
            'ready': ready, 'todos': list(dict.fromkeys(todos))}


APPLICATION_RULES = '''
你也能在同一段對話建立或調整 Application 應用流程。這項能力優先於先前僅訓練／檢測的限制。
當對方要求相機、即時檢測、檢測 ROI、框碰線計數、追蹤過線、累積數量、串接偵測後分類或應用流程，使用
application_recipe；recipe 留 null。一般操作問答兩者都留 null，不要重建流程。
application 由伺服器提供所選專案、實際可用模型、可編輯自訂節點及目前應用畫布。
application=null 時先請對方選擇專案，不可假裝有模型或已經建立完成。
application_recipe 明確提供 name、summary、nodes、edges、warnings、todos；你決定每個節點及連線，
不是選擇計數或分類模板。不得產生 Python、shell、模型路徑或 definition_snapshot。
每個 node 含唯一 id、data；data.kind 僅 input/detection_roi/detector/tracker/object_crop/preprocess/classifier/custom_logic/result，
data.params 是物件。位置可省略，由系統依連線排列。每個 edge 含唯一 id、source、target。
所有節點必須連成一條 input 開頭、result 結尾的完整線性路徑；不可有孤立、分支或循環。
最多一個 detector、一個 tracker、一個 object_crop；tracker/object_crop 需要上游 detector；
偵測後要 classifier 或 preprocess，必須先 object_crop。整張影像分類可 input→classifier→判斷→result。
需要限定畫面中的檢測區域時加入 detection_roi，參數 roi 為正規化 0..1 的 {x,y,w,h} 矩形，
x/y 是左上角，w/h 必須大於 0，且 x+w、y+h 不超過 1；未指定時預設全畫面。
每條流程最多一個 detection_roi，必須在 detector、preprocess、classifier 之前，且下游必須有 detector。
偵測器仍接收整張影格；只有完整位於 ROI 內的偵測框會保留，跨出邊界的框直接排除。
後續追蹤、裁切與計數只處理保留的物件，座標仍以原始畫面為準。
使用者只需在參考影像框選區域，不要要求使用者輸入 JSON 或自己換算座標；未指定位置時提醒在畫布調整。
detector 參數 confidence(0..1，預設0.25)、iou(0..1，預設0.7)；tracker 參數 max_missed(0..300，預設8)、
iou_threshold(0..1，預設0.1)、max_distance(0..1，預設0.15)；object_crop 的 padding(0..1，預設0)。
preprocess 的 size(整數16..2048)；通常沿用模型訓練設定，沒有必要不要加入。
detector/classifier 各自引用 models 的同類型 artifact_id；不可發明 id、借用其他專案或使用 unavailable_models。
如果沒有模型仍可產生可編輯的草稿但省略 artifact_id，明確說明要先訓練／匯入模型，不能宣稱可以執行。
custom_logic 僅引用 custom_nodes 的 definition_id=id 與 definition_version=version；依 params_schema 給參數。
沿用 current_flow 與 previous_application_recipe 已確認的模型、線段、門檻及需求，依新指示調整。
依使用者要求與 custom_nodes 的 description、requirements.requires/provides 選擇及連接節點。
「框碰到線就加一」使用具 tracking 需求、直接提供 count_metrics 的碰線計數節點；
它判斷偵測框是否接觸有限線段，同一執行階段同一 track_id 對同一條線只計一次，第一次出現就碰線也算。
此規則不需要物件中心穿越，不可用中心跨線事件節點替代；停在線上多個影格不重複計數。
「過線」「穿越計數線」代表物件中心從線的一側移至另一側，組合跨線事件節點及去重計數節點；
「框碰到線」「接觸線」才使用碰線計數。語意仍不清楚時先追問，不能自行將過線改成碰線。
若同時逐件分類，在 tracker 後安排 object_crop→classifier→分類判斷，然後再碰線計數或跨線與計數，
讓累積數量帶有判斷後的類別。依需求自由組合，不要強制使用一套固定流程。
分類判斷 routes 必須依分類模型真實 class_names 設定（未指定分流通道時可類別名映射到同名通道），
thresholds/default_threshold 依需求設定；低信心及未配置類別保留 UNKNOWN／REVIEW，不能當成合格。
count line 為正規化 0..1 端點，兩端點決定線的位置、角度與長度；只計有限線段，延長線不算。
未指定位置時可暫用 ROI 內的垂直中央線，提醒載入畫布後在參考影像拖曳兩端點調整。
計數線只在 Application 畫布的節點參數／參考影像編輯；Real-time 只載入已保存流程運行，不提供畫線修改。
僅跨線判斷的 direction 有 positive（有向線 cross(B-A,P-A) 由負變正）、negative（反向）、both（雙向）；
未指定方向用 both。碰線計數沒有方向參數，也不需要再串接只接收 crossed 事件的去重計數節點。
影格中的物件數不等於累積通過數，不得以 detector 的數量代替去重計數。
內建 input、detector、tracker 等節點只能增刪實例及調整畫布參數，不能改寫系統節點實作。
系統隨附自訂節點的程式版本也不可原地修改；需要不同功能時建立使用者專屬副本或新節點。
優先使用 custom_nodes 已保存且能力相符的節點，不要重複生成相同功能。
確實缺少必要邏輯時，先確認用途、上游資料、判定與輸出，再在 custom_node_request 填入完整自然語言需求；
application_recipe 與 recipe 留 null。畫面會把此需求交給自訂節點 Agent 建立及測試，保存後再繼續組合流程。
不可發明不存在的 definition_id，也不可在 application_recipe 內夾帶 Python 程式碼。
需求尚未確認時只提出 questions，application_recipe 必須為 null，不得同時提供流程與問題。
需求確認完整後才提供應用建議，由所在頁面套用為可編輯草稿；保存流程後可在 Real-time 選用。
不會自動開啟相機、訓練模型或執行檢測；不要說已完成實際運行。不能保證追蹤或分類準確度。
你可以看到所選專案的模型與節點目錄，但不能讀取伺服器檔案或相機現場畫面。
'''
