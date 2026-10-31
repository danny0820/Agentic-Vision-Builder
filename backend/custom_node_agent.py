"""Generate editable Python nodes through the workstation's configured Agent."""

import ast
import copy
import json
from typing import Literal
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from starlette.concurrency import run_in_threadpool

from . import agent_provider

GUIDANCE_VERSION = 'custom-node-abi-2026-09-26.1'
ALLOWED_IMPORTS = frozenset({'math', 'collections', 'statistics', 'itertools',
    'functools', 'json', 'copy', 're', 'decimal', 'fractions', 'operator',
    'bisect', 'heapq', 'typing', '__future__'})
PAYLOAD_FIELDS = frozenset({'frame', 'objects', 'events', 'outputs', 'metrics'})


class ClarifyingQuestion(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str = Field(min_length=1, max_length=40, pattern=r'^[a-z][a-z0-9_]*$')
    question: str = Field(min_length=1, max_length=600)
    options: list[str] = Field(min_length=2, max_length=4)

    @field_validator('question', 'options')
    @classmethod
    def meaningful(cls, value):
        items = value if isinstance(value, list) else [value]
        if any(not isinstance(item, str) or not item.strip() or len(item) > 200
               for item in items) or len(set(items)) != len(items):
            raise ValueError('問題與選項必須是不同的非空文字，選項最多 200 字')
        return value


class ClarifyingAnswer(BaseModel):
    model_config = ConfigDict(extra='forbid')
    question_id: str = Field(min_length=1, max_length=40)
    answer: str = Field(min_length=1, max_length=600)

    @field_validator('answer')
    @classmethod
    def meaningful(cls, value):
        if not value.strip():
            raise ValueError('回答不可空白')
        return value.strip()


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    prompt: str = Field(min_length=1, max_length=12000)
    current_flow: dict | None = None
    upstream_sample: dict | None = None
    definition: dict | None = None
    base_revision: int | None = None
    required_checks: list[Literal['crossing', 'count', 'classification']] = Field(
        default_factory=list, max_length=3)
    previous_questions: list[ClarifyingQuestion] = Field(default_factory=list, max_length=3)
    answers: list[ClarifyingAnswer] = Field(default_factory=list, max_length=3)

    @model_validator(mode='after')
    def known_answers(self):
        ids = [question.id for question in self.previous_questions]
        answered = [answer.question_id for answer in self.answers]
        if len(set(ids)) != len(ids) or len(set(answered)) != len(answered):
            raise ValueError('問題與回答 ID 不可重複')
        if set(answered) - set(ids):
            raise ValueError('回答必須對應這次待確認的問題')
        return self


class GeneratedReply(BaseModel):
    model_config = ConfigDict(extra='forbid')
    explanation: str = Field(min_length=1, max_length=8000)
    definitions: list[dict] = Field(default_factory=list, max_length=4)
    questions: list[ClarifyingQuestion] = Field(default_factory=list, max_length=3)

    @model_validator(mode='after')
    def choose_questions_or_definitions(self):
        if bool(self.questions) == bool(self.definitions):
            raise ValueError('請只提供問題或節點定義，不可同時提供或全部留空')
        if len({question.id for question in self.questions}) != len(self.questions):
            raise ValueError('問題 ID 不可重複')
        return self


def system_prompt():
    return '''你是 InspectFlow AI 的自訂 Python 節點開發助手。依這次需求寫出真正可修改的
Python 3.12 原始碼；不要回傳模板 ID、既有節點選項或固定應用。使用者將在畫布自行拉線。
對方不需要懂程式。explanation 用日常語言說明用途、使用方式與尚缺的模型或連線，
不要要求對方填 JSON、schema、state、測試案例或手動選驗收項目。平台已提供 current_flow、
available_models 與可用的 upstream_sample；你負責產生程式和測試。
可調參數都須有繁體中文 title 和簡短 description。優先使用數字、文字、開關、enum、
具名 properties 群組或有 items 的清單，讓介面能以表單呈現；不要要求對方手寫 JSON。
先判斷關鍵需求是否已明確：來源與上游資料、何時觸發、是否同一物件去重、方向或
分類規則、預期輸出。能依已給資訊和安全預設完成時直接產生節點，不要重複詢問。
若兩種合理解讀會寫出不同功能（例如「碰線」與「中心跨線」、逐影格數量與累積去重），
先用 questions 提出 1 到 3 個具體選擇題，附上「還不確定」選項；此時 definitions 必須是空陣列，
explanation 用日常語言說明為何需要確認，不得先猜測並產生程式。
previous_questions 與 answers 是前次追問及使用者回答；沿用已確認的條件，不重複詢問。
問題的 id 使用不同的英文小寫字母、數字與底線，第一個字必須是英文字母。
回覆純 JSON；需求未明確時格式為：
{"explanation":"需要確認的原因", "questions":[{"id":"count_rule","question":"如何計數？","options":["框碰線","中心跨線","還不確定"]}],"definitions":[]}。
需求明確時 questions 必須是空陣列，格式為：
{"explanation":"用途、接在哪個上游之後及限制", "questions":[], "definitions":[{
"name":"名稱", "description":"用途", "purpose":"generic|crossing|count|classification",
"requirements":{"requires":[],"provides":[]},
"code":"完整 Python 原始碼", "params_schema":{"type":"object","properties":{}},
"output_schema":{"type":"object"}, "initial_state":{},
"tests":[{"payload":{},"expected":{"outputs":{},"events":[],"metrics":{}}}]}]}。
name 與 description 是給使用者看的繁體中文（例如「高寬比判定」），需求有指定名稱時沿用；不要用英文識別碼或 snake_case。
比例依中文字面順序計算：高寬比＝高÷寬，寬高比＝寬÷高；description 寫出算式。
每個測試案例都必須有非空 expected，預期值必須由案例的物件、座標、信心分數推導。
generic 至少 1 筆，classification 至少 2 筆，crossing/count 至少 3 筆連續測試。
required_checks 是呼叫端提供的驗收要求，必須有各個對應 purpose 的節點並通過獨立驗收，
不得把 purpose 改成 generic 來繞過要求。required_checks 為空時仍需依實際功能正確選擇 purpose，
跨線、去重計數、分類判斷會自動驗證；其他功能可使用 generic，不用請對方選測試種類。
不要設定 id/version/code_hash。origin 由平台設定。最多 4 個節點。
每個 definition 必須有 requirements，包含 requires（上游需要的能力）及 provides（本節點提供的能力）
兩個字串陣列；各最多 16 項、每項非空且最多 64 字。沒有需求或提供能力時填空陣列。
已知能力名稱：tracker 提供 tracking，classifier 提供 classification，跨線節點提供 crossed_events，
分類判斷提供 decisions，累積計數提供 count_metrics。依實際功能宣告，不依節點名稱或 ID 推測。
修改 existing_definition 時保留仍適用的 requirements；若功能改變，依新程式更新，不可無故省略。

固定 API：def run(payload, state, params): 回傳 dict，必須有 outputs(dict), state(dict),
events(list of dict), metrics(dict)。只輸入/輸出有限 JSON，使用 math、collections、statistics、
itertools、functools、json、copy、re、decimal、fractions、operator、bisect、heapq、typing
這些標準函式庫；不可使用檔案、網路、第三方套件、相機、模型、程序、隨機數或系統時間。
不要呼叫 open/eval/exec/compile/__import__/input，不要使用 global 或反射 dunder 存取。
自由使用條件、迴圈、輔助函式。state 每個 Session/節點獨立，所有記憶都放在回傳的 state，
不要依賴 global。空 objects 合法。不要修改 payload；輸出統計為快照，不是增量。
payload = {frame:{session_id,run_epoch,frame_id,timestamp,width,height,source},
objects:[{object_id,track_id?,observed,bbox:[x1,y1,x2,y2],label,confidence,
classification?:{label,confidence,classes:[{name,confidence}]}}],events:[],outputs:{},metrics:{}}。
payload 沒有 image、detections、predictions、model、tracks 等根欄位，請勿杜撰。
需要上游自訂欄位時從 payload.outputs[節點實例 ID] 讀取，並說明該上游依賴。
track_id 通常是字串，視為不透明身份值，不做 int() 轉換；無 track_id 時不進行跨線計數。
原始 bbox 為原圖像素。中心穿越用框中心；偵測框碰線則用整個 bbox 與有限線段相交，兩者不可混用。
每張影格 events 只含這次上游的新事件。內建 detection_roi 不裁切送入模型的影格，
而是在整張影格偵測後只保留完整位於 ROI 內的框；自訂節點只接收過濾後的 JSON 物件。
outputs/metrics 以節點實例 ID 命名，透過 payload.outputs 與 payload.metrics 讀取上游。
outputs.objects 可回傳帶有 decision_label、route、reason 等自訂欄位的物件清單，
平台會保留 object_id/bbox/track_id 和原始 classification。不要偽造模型或 track_id。
outputs.objects 中每個 object_id 必須唯一且來自輸入物件；可過濾物件、增加決策欄位，
但不要變更原始 bbox/track_id/observed/label/confidence/classification。
params_schema/output_schema 使用有限 JSON Schema：type/properties/required/items/enum/
default/minimum/maximum/additionalProperties；params 的 default 由平台填入。
output_schema 只驗證 run 回傳值中的 outputs 物件，不驗證整份回傳值，也不驗證 metrics、state 或 events。
若需求把統計寫在 metrics.visible_count，且 outputs 為空，output_schema 應是
{"type":"object","properties":{},"additionalProperties":false}，不可 required:["visible_count"]。
只有實際放在 outputs 的欄位才能列入 output_schema。測試 expected.outputs 必須符合該 schema，
expected.metrics 則分開列出統計預期值。修正 schema 不可擅自把使用者要求的 metrics 移到 outputs。
也支援 input_schema（預設 object）、format、title、description、minItems/maxItems、
minLength/maxLength。type 僅支援 object/array/string/number/integer/boolean/null/line。
不支援 $ref/oneOf/anyOf/pattern/nullable、type 陣列、以 schema 作 additionalProperties。
properties 每一欄都要給正確 type；additionalProperties 只能布林，required 是欄位名稱陣列。
線段參數為 type:object, format:line，default:{x1:0.5,y1:0.1,x2:0.5,y2:0.9}。
line.properties 的 x1/y1/x2/y2 都是 number，可加 minimum:0,maximum:1；四欄 required。
設定及保存使用正規化座標，run 收到的 line 已由平台轉為原圖像素；不可再次乘寬高。
不要宣称可以從文字需求學會新產品。只使用 available_models 的實際類別；缺少模型
應在 explanation 說明需要先訓練/選取，仍可生成對應可設定的邏輯節點。

若需求是跨線，purpose=crossing：params line,line_id,direction=positive|negative|both,
margin=2,confirm_frames=1,max_gap_seconds=1。positive 是有向線段 cross(B-A,P-A)
由負側往正側，negative 反向。必須真正與有限線段相交，不能只過延伸線；只用 observed
物件連續可靠觀測，首次出現在下游不算。state 記住上次點/穩定側/候選；候選過容許帶
且新側 confirm_frames 次才發 crossed，回原側取消，久未觀測取消。不可用固定 x=50
或只檢查 x 值，要支援使用者任意方向線段與 negative/both。predicted-only 不更新點，
取消該 track 的未確認候選與前次觀測，下一筆 observed 作為新的初始觀測，不補算。
增加 max_tracks:integer default128；使用 timestamp 清理超過 max_gap_seconds 的追蹤狀態，
清理後還超過 max_tracks 時明確 raise ValueError，不丟棄正在使用中的身份。
事件 {type:'crossed',track_id,line_id,run_epoch,frame_id,direction,label}；不內建累積計數。
若需求是累積計數，purpose=count：讀上述 crossed 事件，用 (run_epoch,track_id,line_id)
去重，忽略其他事件；回傳 metrics {total:整數,by_class:{類別:整數}}。同 track 不同線可算。
增加 max_keys:integer default512；達上限明確 raise ValueError，不能移除已計數鍵偷偷重算。
事件的 track_id 是不透明值，保留 run_epoch 與 line_id；UNKNOWN 必須保留且可累計。
state 與 metrics 各最多 1 MiB；單次請求／回覆最多 4 MiB，outputs/events/metrics 必須是有限 JSON，任何容量錯誤會中止這次執行。
計數與跨線通常需要兩個獨立的可編輯節點，既有 detector/tracker 由使用者拉線連入。
若需求是分類判斷，purpose=classification：從 classification 中取模型結果，
params thresholds:object、routes:object、default_threshold:number=0.8；
label 必須在 routes，confidence >= thresholds[label]（或 default_threshold）才分流。
缺少 classification 或為 null、缺少 label/confidence、分數非數值／bool／不在 0..1 時，
一律 decision_label='UNKNOWN', route='REVIEW'。等於門檻應通過，不要用 > 排除等號。
否則 decision_label='UNKNOWN', route='REVIEW'；通過時 decision_label=label,
route=routes[label]。寫入 outputs.objects，保留所有其他資料，不把 UNKNOWN 偷當合格。
若使用者明確要求其他規則，purpose=generic 並實作其規則，不要強制套上述應用。
若需求是「偵測框碰到線就加一」，purpose=generic：bbox 必須與有限線段相交（包含邊界及端點），
requirements 必須是 {"requires":["tracking"],"provides":["count_metrics"]}，以便組合流程時檢查追蹤依賴。
首次出現即碰線也計數，不要求框中心穿越；不碰線但越過延伸線不算。只使用 observed 且有 track_id
的物件，以 (run_epoch,track_id,line_id) 去重，同一產品停在線上或再次碰線不能重算。沿用
max_keys 容量限制及 total/by_class 指標；不要再接只讀 crossed 事件的舊去重節點重複計數。
自備連續影格測試，包含初次碰線、持續碰線、離開後返回、有限線段外、斜線及 predicted-only。
prerequisites 描述目前流程缺少的偵測、追蹤、分類模型或上游事件。缺少時仍可建立判斷程式，
但 explanation 要明確說明怎麼接上既有節點、哪個模型尚未選取；不可宣稱整條應用已完成。
平台會跑獨立測試；失敗時依據 repair.errors/diagnostics 修改原始碼，不只修改預期答案。
測試與實際執行使用同一份 ABI，測試 payload 的 frame 必須有 width/height/timestamp/
frame_id/run_epoch，計數線 params 測試仍填正規化值，平台負責轉像素。例：有向線
(50,20)→(50,80) 的正向是中心從 x=70 到 x=30；不要把方向的符號想反。
'''


def preflight_definition(definition):
    """Diagnostics for generated code, not a Python security boundary."""
    from .custom_runner import check_schema, validate_schema

    diagnostics = []
    try:
        tree = ast.parse(definition.get('code', ''))
    except (SyntaxError, ValueError, TypeError, RecursionError) as exc:
        return {'passed': False, 'diagnostics': [{'code': 'syntax',
            'line': getattr(exc, 'lineno', None), 'message': str(exc)[:1000]}]}

    def issue(node, code, message):
        diagnostics.append({'code': code, 'line': getattr(node, 'lineno', None),
                            'message': message})

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module or ''])
            for name in names:
                if name.split('.')[0] not in ALLOWED_IMPORTS or getattr(node, 'level', 0):
                    issue(node, 'unsupported_import', f'import {name} 不在 Agent 節點的標準函式庫清單中')
        elif isinstance(node, ast.Global):
            issue(node, 'global_state', '不可使用 global；跨影格資料請放在回傳的 state')
        elif isinstance(node, ast.Attribute) and node.attr.startswith('__'):
            issue(node, 'reflection', '不要使用反射 dunder 存取；請操作 JSON 資料')
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {
                'open', 'eval', 'exec', 'compile', '__import__', 'input', 'breakpoint', 'globals', 'locals', 'vars'}:
            issue(node, 'unsupported_call', f'{node.func.id} 不適用於隔離的 JSON 判斷節點')
        key = None
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == 'payload':
            key = node.slice.value if isinstance(node.slice, ast.Constant) else None
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and (
                isinstance(node.func.value, ast.Name) and node.func.value.id == 'payload'
                and node.func.attr == 'get' and node.args and isinstance(node.args[0], ast.Constant)):
            key = node.args[0].value
        if isinstance(key, str) and key not in PAYLOAD_FIELDS:
            issue(node, 'unknown_payload_field', f'payload.{key} 不在 ABI 中；請使用 objects 或 outputs[上游節點 ID]')
    # Test outputs are exact expectations, so a schema that rejects them
    # cannot pass. Catch this contract mismatch before invoking the sandbox and
    # send the same actionable diagnosis to the bounded Agent repair loop.
    try:
        output_schema = validate_schema(definition.get('output_schema', {'type': 'object'}))
    except (ValueError, TypeError, AttributeError):
        output_schema = None  # validate_definition reports malformed schemas.
    cases = definition.get('tests', [])
    if output_schema is not None and isinstance(cases, list):
        for index, case in enumerate(cases[:64]):
            expected = case.get('expected') if isinstance(case, dict) else None
            if not isinstance(expected, dict) or 'outputs' not in expected:
                continue
            try:
                check_schema(expected['outputs'], output_schema, f'tests[{index}].expected.outputs')
            except ValueError as exc:
                issue(None, 'output_schema_mismatch',
                      f'{exc}。output_schema 只驗證 outputs，不包含 metrics、state 或 events；'
                      '請依原始需求修正 schema 或程式，保留指定的輸出位置，不要只修改測試預期值。')
    return {'passed': not diagnostics, 'diagnostics': diagnostics[:30]}


def prerequisites(purposes, flow, models, sample=None):
    nodes = (flow or {}).get('nodes', [])
    data = [node['data'] for node in nodes if isinstance(node, dict)
            and isinstance(node.get('data'), dict)] if isinstance(nodes, list) else []
    kinds = {item['kind'] for item in data if isinstance(item.get('kind'), str)}
    needs = []
    if 'crossing' in purposes:
        for kind, message in [('detector', '先用偵測器取得產品原圖座標'),
                              ('tracker', '跨線判斷前接追蹤節點，使用 observed 與 track_id')]:
            needs.append({'node_kind': kind, 'satisfied': kind in kinds, 'message': message})
    if 'count' in purposes:
        events = (sample or {}).get('events', [])
        connected = any(item.get('definition_snapshot', {}).get('generation_purpose') == 'crossing'
                        for item in data if isinstance(item.get('definition_snapshot', {}), dict))
        supplied = isinstance(events, list) and any(isinstance(event, dict) and event.get('type') == 'crossed' for event in events)
        needs.append({'node_kind': 'crossing', 'satisfied': connected or supplied,
                      'message': '上游先產生 crossed 事件，再接此去重累計節點'})
    if 'classification' in purposes:
        available = {item['id'] for item in models if item.get('method') == 'classifier'}
        selected = any(item.get('kind') == 'classifier' and isinstance(item.get('artifact_id'), str)
                       and item['artifact_id'] in available for item in data)
        needs.append({'node_kind': 'classifier', 'satisfied': selected,
                      'model_available': bool(available),
                      'message': '上游接已綁定實際分類模型的 classifier；文字判斷程式不會學會新類別'})
        if 'detector' in kinds:
            needs.append({'node_kind': 'object_crop', 'satisfied': 'object_crop' in kinds,
                          'message': '多件產品需要在 detector 後逐件裁切，再接 classifier'})
    return needs


def _models(api, pid):
    with api.db() as connection:
        rows = connection.execute(
            'SELECT body FROM artifacts WHERE project_id=? ORDER BY rowid DESC', (pid,)).fetchall()
    result = []
    for row in rows:
        artifact = json.loads(row['body'])
        if artifact.get('deleted_at'):
            continue
        result.append({'id': artifact['id'], 'method': artifact['method'],
                       'class_names': artifact.get('metadata', {}).get('class_names', [])})
    return result[:100]


def _error_text(exc):
    # Syntax details are useful; never reflect Pydantic input fields wholesale.
    if hasattr(exc, 'errors'):
        return '; '.join(f'{".".join(map(str, item["loc"]))}: {item["type"]}'
                         for item in exc.errors(include_input=False)[:10])
    return str(getattr(exc, 'detail', exc))[:2000]


def _parse_reply(text):
    value = text.strip()
    if value.startswith(('```json\n', '```JSON\n', '```\n')) and value.endswith('```'):
        value = value.split('\n', 1)[1][:-3].strip()
    # Gemini sometimes appends a second object or a note after the reply; the first object is the reply.
    reply, _ = json.JSONDecoder().raw_decode(value)
    return GeneratedReply.model_validate(reply)


def generate(api, pid, body):
    from .custom_nodes import test_definition, validate_definition
    from .custom_runner import runner_status
    from .custom_node_checks import check_generated_definition

    project = api.load_project(pid)
    revision = project.revision
    if body.base_revision is not None and body.base_revision != revision:
        raise HTTPException(409, '專案已變更，請重新載入後產生節點')
    required = list(dict.fromkeys(body.required_checks))
    models = _models(api, pid)
    prior_questions = {question.id: question for question in body.previous_questions}
    answered = [{**answer.model_dump(),
                 'question': prior_questions[answer.question_id].question,
                 'options': prior_questions[answer.question_id].options}
                for answer in body.answers]
    context = {'request': body.prompt, 'current_flow': body.current_flow,
               'upstream_sample': body.upstream_sample,
               'existing_definition': body.definition, 'available_models': models,
                'previous_questions': [question.model_dump() for question in body.previous_questions],
                'answers': answered,
               'required_checks': required, 'guidance_version': GUIDANCE_VERSION,
               'prerequisites': prerequisites(required, body.current_flow, models, body.upstream_sample),
               'node_catalog': ['input', 'detection_roi', 'detector', 'tracker', 'object_crop',
                                'preprocess', 'classifier', 'custom_logic', 'result']}
    try:
        context_size = len(json.dumps(context, ensure_ascii=False, allow_nan=False))
    except (ValueError, TypeError, RecursionError) as exc:
        raise HTTPException(422, '流程／樣本必須是有限大小的 JSON') from exc
    if context_size > 200000:
        raise HTTPException(422, '流程／樣本內容太大，請只提供這個節點需要的資料')
    session = agent_provider.prepare_session(api.ROOT)
    readiness = runner_status()
    definitions, results, explanation, errors, drafts, diagnostics = [], [], '', [], [], []
    questions = []
    reply, purposes = {}, set()
    attempts, last_reviewable = [], None
    # Every attempt is a separate model call; callers meter the sum (the Agent run's token budget).
    usage = {'prompt': 0, 'cached': 0, 'output': 0, 'thoughts': 0}
    for attempt in range(3):
        try:
            reply = agent_provider.complete(api.ROOT, system_prompt(),
                json.dumps(context, ensure_ascii=False, allow_nan=False), [], session=session,
                max_output_tokens=32768)
            for key, value in (reply.get('usage') or {}).items():
                if key in usage and isinstance(value, int):
                    usage[key] += value
        except HTTPException as exc:
            if last_reviewable is None:
                raise
            definitions, drafts, results, explanation, diagnostics, purposes, errors = copy.deepcopy(last_reviewable)
            failure = '修正請求未完成，保留上一版程式與測試：' + _error_text(exc)
            errors.append(failure)
            diagnostics.append({'definition_index': None, 'code': 'provider',
                                'line': None, 'message': failure})
            attempts.append({'attempt': attempt, 'stage': 'provider', 'passed': False,
                             'status_code': exc.status_code, 'errors': [_error_text(exc)]})
            break
        definitions, results, errors, drafts, diagnostics, purposes = [], [], [], [], [], set()
        try:
            if not isinstance(reply.get('text'), str) or len(reply['text']) > 200000:
                raise ValueError('Agent 原始碼回覆無效或超過大小限制')
            generated = _parse_reply(reply['text'])
            explanation = generated.explanation
            if generated.questions:
                questions = [question.model_dump() for question in generated.questions]
                attempts.append({'attempt': attempt, 'stage': 'clarification',
                                 'passed': True, 'errors': []})
                break
            drafts = copy.deepcopy(generated.definitions)
            for index, raw in enumerate(generated.definitions):
                tested = {'passed': False, 'results': [], 'error': None, 'elapsed_ms': 0}
                try:
                    source = dict(raw)
                    purpose = source.pop('purpose', 'generic')
                    if purpose not in ('generic', 'crossing', 'count', 'classification'):
                        raise ValueError('purpose 必須為 generic/crossing/count/classification')
                    for key in ('id', 'version', 'code_hash', 'created_at', 'base_version'):
                        source.pop(key, None)
                    source['origin'] = 'agent'
                    source['generation_purpose'] = purpose
                    source['guidance_version'] = GUIDANCE_VERSION
                    if 'requirements' not in source:
                        raise ValueError('新產生的節點必須提供 requirements.requires 與 requirements.provides 能力清單')
                    preflight = preflight_definition(source)
                    tested['preflight'] = preflight
                    diagnostics.extend({'definition_index': index, **item}
                                       for item in preflight['diagnostics'])
                    definition = validate_definition(source)
                    definitions.append(definition)
                    purposes.add(purpose)
                    if not preflight['passed']:
                        raise ValueError('; '.join(item['message'] for item in preflight['diagnostics']))
                    minimum = {'generic': 1, 'classification': 2, 'crossing': 3, 'count': 3}[purpose]
                    if len(definition['tests']) < minimum or not all(
                            case.get('expected') for case in definition['tests']):
                        raise ValueError(f'{purpose} 節點必須有至少 {minimum} 筆測試，每筆含非空 expected')
                    if not readiness['ready']:
                        raise ValueError(readiness['detail'])
                    tested = {**test_definition(definition), 'preflight': preflight}
                    independent = (check_generated_definition(definition, purpose,
                                      sample=body.upstream_sample) if tested['passed']
                                   else {'passed': False, 'checks': [], 'error': '請先修正節點測試'})
                    tested['independent'] = independent
                    tested['passed'] = tested['passed'] and independent['passed']
                    if not tested['passed']:
                        tested['error'] = tested.get('error') or independent.get('error') or '測試未通過'
                except (ValueError, TypeError, KeyError, RuntimeError, RecursionError, HTTPException) as exc:
                    tested['error'] = _error_text(exc)
                    diagnostics.append({'definition_index': index, 'code': 'validation',
                                        'line': None, 'message': tested['error']})
                results.append(tested)
                if not tested['passed']:
                    errors.append(f'節點 {index + 1} ({raw.get("name", "未命名")}): {tested["error"]}')
            missing = sorted(set(required) - purposes)
            if missing:
                errors.append('缺少使用者要求的驗收節點 purpose: ' + ', '.join(missing))
        except (ValueError, TypeError, KeyError, RuntimeError, RecursionError, HTTPException) as exc:
            errors.append(_error_text(exc))
            diagnostics.append({'definition_index': None, 'code': 'reply',
                                'line': None, 'message': _error_text(exc)})
        attempts.append({'attempt': attempt, 'stage': 'validation', 'passed': not errors,
                         'errors': errors[:]})
        if drafts:
            last_reviewable = copy.deepcopy((definitions, drafts, results, explanation,
                                            diagnostics, purposes, errors))
        elif last_reviewable is not None:
            current_errors, current_diagnostics = errors, diagnostics
            definitions, drafts, results, explanation, diagnostics, purposes, _ = copy.deepcopy(last_reviewable)
            errors = current_errors
            diagnostics.extend(current_diagnostics)
        if not errors or not readiness['ready']:
            break
        context['repair'] = {'previous_reply': reply['text'][:120000], 'errors': errors,
                             'diagnostics': diagnostics[:30]}

    if api.load_project(pid).revision != revision:
        raise HTTPException(409, '產生節點期間專案已變更，請重新載入後再產生')
    return {'definitions': definitions, 'questions': questions,
            'drafts': drafts, 'explanation': explanation,
            'tests': results, 'diagnostics': diagnostics,
            'attempts': attempts,
            'passed': bool(definitions) and not errors, 'error': '\n'.join(errors) or None,
            'repair_attempts': attempt, 'provider': reply.get('provider', session.provider),
            'model': reply.get('model', session.model), 'usage': usage, 'project_revision': revision,
            'runner': readiness, 'guidance_version': GUIDANCE_VERSION,
            'required_checks': required,
            'prerequisites': prerequisites(set(required) | purposes, body.current_flow, models, body.upstream_sample)}


def register(app, api):
    router = APIRouter()

    @router.post('/api/projects/{pid}/custom-node-agent')
    async def create_node(pid: str, body: GenerateRequest):
        return await run_in_threadpool(generate, api, pid, body)

    app.include_router(router)
