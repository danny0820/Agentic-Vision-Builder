"""Typed workflow recipes and version-independent workspace drafts."""
import hashlib
import json
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .yolo_augmentation import YOLO_AUGMENTATION_KINDS

Method = Literal['patchcore', 'classifier', 'detector', 'pixel_compare']
Mode = Literal['train', 'inference']
OFFLINE_AUGMENTATION_KINDS = frozenset({'augment_flip', 'augment_rotate', 'augment_color'})
AUGMENTATION_KINDS = OFFLINE_AUGMENTATION_KINDS | YOLO_AUGMENTATION_KINDS
IMAGE_PROCESSING_KINDS = frozenset({'image_adjust', 'denoise', 'grayscale', 'clahe'})


class Rect(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)

    @model_validator(mode='after')
    def bounds(self):
        if self.x + self.w > 1.000001 or self.y + self.h > 1.000001:
            raise ValueError('區域不可超出影像')
        return self


class Box(Rect):
    label: str = Field(min_length=1, max_length=80)

    @model_validator(mode='after')
    def clean_label(self):
        self.label = self.label.strip()
        if not self.label:
            raise ValueError('物件類別不可空白')
        return self


class TrainingConfig(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    model_path: str = ''
    dataset_path: str = ''
    dataset_id: str = Field(default='', pattern=r'^(|[0-9a-f]{32})$')
    train_ratio: float = Field(default=.8, ge=.05, le=.95)
    size: int = Field(default=256, ge=64, le=1024, multiple_of=32)
    coreset_ratio: float = Field(default=.1, gt=0, le=1)
    max_vectors: int = Field(default=50000, ge=1, le=50000)
    epochs: int = Field(default=30, ge=1, le=1000)
    batch: int = Field(default=8, ge=1, le=256)
    learning_rate: float = Field(default=.001, gt=0, le=1)
    patience: int = Field(default=10, ge=0, le=1000)
    seed: int = Field(default=0, ge=0, le=2147483647)
    device: str = Field(default='cuda', pattern=r'^(cpu|auto|mps|cuda|cuda:\d+|\d+)$')


class NodeData(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    kind: Literal['input', 'reference', 'align', 'crop', 'preprocess', 'patchcore',
                  'image_adjust', 'denoise', 'grayscale', 'clahe',
                  'augment_flip', 'augment_rotate', 'augment_color',
                  'augment_mosaic', 'augment_mixup', 'augment_cutmix', 'augment_hsv',
                  'pixel_compare', 'threshold', 'result', 'detector', 'classifier',
                  'detection_filter', 'detection_decision', 'classification_decision',
                  'train_input', 'train_patchcore', 'feature_extract', 'coreset', 'memory_bank',
                  'train_classifier', 'train_detector', 'validation', 'publish']
    label: str = ''
    size: int = Field(default=256, ge=64, le=1024)
    match_threshold: float = Field(default=.7, ge=0, le=1)
    confidence: float = Field(default=.25, ge=0, le=1)
    class_names: list[str] = Field(default_factory=list, max_length=100)
    normal_classes: list[str] = Field(default_factory=lambda: ['OK', 'normal'], max_length=100)
    expected_count: int = Field(default=-1, ge=-1, le=10000)
    decision_enabled: bool = True
    iou: float = Field(default=.7, gt=0, le=1)
    flip_axis: Literal['horizontal', 'vertical', 'both'] = 'horizontal'
    rotation_angle: Literal[90, 180, 270] = 90
    augment_probability: float = Field(default=.15, ge=0, le=1)
    hsv_h: float = Field(default=.015, ge=0, le=1)
    hsv_s: float = Field(default=.4, ge=0, le=1)
    hsv_v: float = Field(default=.2, ge=0, le=1)
    augment_brightness: int = Field(default=20, ge=0, le=100)
    augment_contrast: float = Field(default=.2, ge=0, le=.9)
    brightness: int = Field(default=0, ge=-100, le=100)
    contrast: float = Field(default=1., ge=.1, le=3)
    blur_kernel: int = Field(default=3, ge=1, le=15)
    clip_limit: float = Field(default=2., ge=.1, le=10)
    tile_grid_size: int = Field(default=8, ge=2, le=16)

    @field_validator('blur_kernel')
    @classmethod
    def odd_blur_kernel(cls, value):
        if value % 2 == 0:
            raise ValueError('降噪核心大小必須是 1 到 15 的奇數')
        return value


class Node(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    type: Literal['inspection'] = 'inspection'
    position: dict[str, float] = Field(default_factory=lambda: {'x': 0, 'y': 0})
    data: NodeData


class Edge(BaseModel):
    id: str
    source: str
    target: str
    sourceHandle: str | None = None
    targetHandle: str | None = None


class Workflow(BaseModel):
    nodes: list[Node] = Field(default_factory=list, max_length=40)
    edges: list[Edge] = Field(default_factory=list, max_length=80)

    @model_validator(mode='after')
    def merge_legacy_patchcore_training(self):
        # Only collapse the intact legacy chain; broken drafts must still fail
        # validation. Inference banks and historical input dictionaries stay intact.
        if not any(n.data.kind == 'train_input' for n in self.nodes):
            return self
        groups = [[n for n in self.nodes if n.data.kind == kind]
                  for kind in ('feature_extract', 'coreset', 'memory_bank')]
        if any(len(group) != 1 for group in groups):
            return self
        feature, coreset, bank = [group[0] for group in groups]
        if len({n.id for n in self.nodes}) != len(self.nodes):
            return self
        for node in (feature, coreset, bank):
            if sum(e.target == node.id for e in self.edges) != 1 or sum(e.source == node.id for e in self.edges) != 1:
                return self
        if not all(any(e.source == source and e.target == target and e.targetHandle is None
                       for e in self.edges)
                   for source, target in ((feature.id, coreset.id), (coreset.id, bank.id))):
            return self
        merged = feature.model_copy(deep=True)
        merged.data.kind = 'train_patchcore'
        merged.data.label = 'PatchCore 建庫'
        self.nodes = [merged if n.id == feature.id else n for n in self.nodes
                      if n.id not in (coreset.id, bank.id)]
        self.edges = [e.model_copy(update={'source': feature.id}) if e.source == bank.id else e
                      for e in self.edges if e.target not in (coreset.id, bank.id)]
        return self


class ImageSets(BaseModel):
    train: list[str] = Field(default_factory=list, max_length=10000)
    calibration: list[str] = Field(default_factory=list, max_length=10000)
    test: list[str] = Field(default_factory=list, max_length=10000)

    @model_validator(mode='after')
    def unique(self):
        for values in self.model_dump().values():
            if len(values)!=len(set(values)):
                raise ValueError('流程圖片選取不可重複')
        return self


class Workspace(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    workflow: Workflow = Field(default_factory=Workflow)
    golden_id: str | None = None
    roi: Rect = Field(default_factory=lambda: Rect(x=0, y=0, w=1, h=1))
    template_roi: Rect | None = None
    threshold: float = Field(default=1., ge=0)
    pixel_threshold: float = Field(default=1., ge=0)
    min_area: int = Field(default=30, ge=1, le=10000000)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    image_sets: ImageSets = Field(default_factory=ImageSets)
    # None identifies legacy workspaces whose selections are also collections.
    image_collections: ImageSets | None = None


class Project(Workspace):
    name: str = Field(default='我的檢測專案', min_length=1, max_length=100)
    method: Method = 'patchcore'
    mode: Mode = 'train'
    workspaces: dict[str, Workspace] = Field(default_factory=dict)
    active_versions: dict[str, str] = Field(default_factory=dict)
    revision: int = 0
    calibration: dict | None = None
    calibrations: dict[str, dict] = Field(default_factory=dict)
    migration_required: bool = False


LABELS = {
    'input': '影像輸入', 'reference': '定位基準圖', 'align': '模板定位（平移）',
    'crop': 'ROI 裁切', 'preprocess': '模型前處理', 'patchcore': 'PatchCore 最近鄰評分',
    'image_adjust': '亮度／對比', 'denoise': '高斯降噪',
    'grayscale': '灰階轉換', 'clahe': '局部對比增強（CLAHE）',
    'pixel_compare': '像素差異（非 AI）', 'threshold': '異常判定與區域定位', 'result': '結果顯示',
    'detector': '物件偵測模型', 'classifier': '分類模型', 'detection_filter': '偵測信心／類別篩選',
    'detection_decision': '瑕疵／數量判定', 'classification_decision': '分類品質判定',
    'augment_mosaic': 'Mosaic 四圖拼接', 'augment_mixup': 'MixUp 影像混合',
    'augment_cutmix': 'CutMix 區域混合', 'augment_hsv': 'HSV 色彩擴增',
    'augment_flip': '翻轉擴增', 'augment_rotate': '旋轉擴增', 'augment_color': '亮度／對比擴增',
    'train_input': '訓練資料集', 'train_patchcore': 'PatchCore 建庫',
    'feature_extract': 'PatchCore 特徵提取', 'coreset': 'Coreset 抽樣',
    'memory_bank': 'Memory Bank', 'train_classifier': '分類訓練', 'train_detector': '偵測訓練',
    'validation': '驗證與品質設定', 'publish': '保存檢測版本',
}


def template(method='patchcore', align=False, mode='inference', crop=None):
    if method not in ('patchcore', 'classifier', 'detector', 'pixel_compare'):
        raise ValueError('不支援此方法；舊 DINOv3 流程需轉換為 PatchCore')
    if mode == 'train' and method == 'pixel_compare':
        raise ValueError('像素差異只供非 AI 影像練習')
    if crop is None:
        crop = method not in ('classifier', 'detector')
    prefix = ['train_input' if mode == 'train' else 'input'] + (['align'] if align else []) + (['crop'] if crop else [])
    if method != 'pixel_compare':
        prefix += ['preprocess']
    if mode == 'train':
        kinds = prefix + ['train_' + method] + ['validation', 'publish']
    else:
        kinds = prefix + {'patchcore': ['patchcore', 'threshold', 'result'],
                          'classifier': ['classifier', 'classification_decision', 'result'],
                          'detector': ['detector', 'detection_filter', 'detection_decision', 'result'],
                          'pixel_compare': ['pixel_compare', 'result']}[method]
    size = 224 if method == 'classifier' else 640 if method == 'detector' else 256
    flow = Workflow(nodes=[Node(id=f'n{i}', position={'x': 60 + i * 270, 'y': 240},
                               data=NodeData(kind=k, label=LABELS[k], size=size)) for i, k in enumerate(kinds)],
                    edges=[Edge(id=f'e{i}', source=f'n{i}', target=f'n{i+1}') for i in range(len(kinds)-1)])
    if method == 'patchcore' and mode == 'inference':
        model = next(n for n in flow.nodes if n.data.kind == 'patchcore')
        flow.nodes.append(Node(id='bank', position={'x': model.position['x']-270, 'y': 20},
                               data=NodeData(kind='memory_bank', label=LABELS['memory_bank'])))
        flow.edges.append(Edge(id='bank-model', source='bank', target=model.id, targetHandle='memory'))
    return flow



def align_supervised_inference_drafts(project: Project):
    """Remove legacy draft crops absent from training; frozen versions stay intact."""
    for method in ('classifier', 'detector'):
        if project.active_versions.get(method):
            continue
        training = project.workspaces.get(f'{method}:train')
        inference = project.workspaces.get(f'{method}:inference')
        if training is None or inference is None:
            continue
        if any(node.data.kind == 'crop' for node in training.workflow.nodes):
            continue
        if not any(node.data.kind == 'crop' for node in inference.workflow.nodes):
            continue
        flow = inference.workflow.model_copy(deep=True)
        try:
            order = validate_flow(flow)
        except ValueError:
            # Leave malformed drafts for normal workflow validation to explain.
            continue
        crops = [node for node in order if node.data.kind == 'crop']
        if any(sum(edge.target == node.id for edge in flow.edges) != 1
               or sum(edge.source == node.id for edge in flow.edges) != 1 for node in crops):
            continue
        for node in crops:
            incoming = next(edge for edge in flow.edges if edge.target == node.id)
            outgoing = next(edge for edge in flow.edges if edge.source == node.id)
            outgoing.source = incoming.source
            outgoing.sourceHandle = incoming.sourceHandle
            flow.edges.remove(incoming)
            flow.nodes.remove(node)
        validate_flow(flow)
        inference.workflow = flow
        if project.method == method and project.mode == 'inference':
            project.workflow = flow.model_copy(deep=True)


def validate_flow(flow: Workflow, executable=False, target_id=None, _bank_connected=False):
    nodes = {n.id: n for n in flow.nodes}
    if not nodes or len(nodes) != len(flow.nodes):
        raise ValueError('流程必須有節點，且節點 ID 不可重複')
    is_training = any(n.data.kind == 'train_input' for n in nodes.values())
    if any(n.data.kind in AUGMENTATION_KINDS for n in nodes.values()) and (
        not is_training or not any(n.data.kind in ('train_classifier', 'train_detector') for n in nodes.values())
    ):
        raise ValueError('資料擴增僅適用於分類與 YOLO 訓練流程')
    if any(n.data.kind in YOLO_AUGMENTATION_KINDS for n in nodes.values()) and not any(n.data.kind == 'train_detector' for n in nodes.values()):
        raise ValueError('Mosaic／MixUp／CutMix／HSV 僅適用於 YOLO 物件偵測訓練')
    banks = [n for n in nodes.values() if n.data.kind == 'memory_bank'] if not is_training else []
    if banks:
        if len(banks) != 1:
            raise ValueError('檢測流程只能選取一個 Memory Bank 版本')
        bank = banks[0]
        if any(e.target == bank.id for e in flow.edges):
            raise ValueError('檢測記憶庫是已完成的資源，不接受圖片輸入')
        if target_id == bank.id:
            return [bank]
        query = Workflow(nodes=[n for n in flow.nodes if n.id != bank.id],
                         edges=[e for e in flow.edges if e.source != bank.id])
        order = validate_flow(query, executable, target_id, _bank_connected=True)
        uses_bank = any(n.data.kind == 'patchcore' for n in order)
        if target_id is None or uses_bank:
            links = [e for e in flow.edges if e.source == bank.id]
            if len(links) != 1 or links[0].target not in nodes or nodes[links[0].target].data.kind != 'patchcore' or links[0].targetHandle not in (None, 'memory'):
                raise ValueError('Memory Bank 只能連接 PatchCore 的記憶庫輸入')
        if uses_bank:
            order.insert(next(i for i, n in enumerate(order) if n.data.kind == 'patchcore'), bank)
        return order
    if any(e.targetHandle == 'memory' for e in flow.edges):
        raise ValueError('記憶庫輸入只能連接已完成的 Memory Bank')
    if target_id is not None:
        if target_id not in nodes:
            raise ValueError('找不到指定執行節點')
        ancestors = set()
        current = target_id
        while True:
            if current in ancestors:
                raise ValueError('上游流程存在循環')
            if current not in nodes:
                raise ValueError('上游節點不存在')
            ancestors.add(current)
            parents = [e.source for e in flow.edges if e.target == current]
            if len(parents) > 1:
                raise ValueError('影像節點只能有一個輸入')
            if not parents:
                break
            current = parents[0]
        nodes = {k: v for k, v in nodes.items() if k in ancestors}
        flow = Workflow(nodes=list(nodes.values()), edges=[e for e in flow.edges if e.source in ancestors and e.target in ancestors])
    incoming = {i: [] for i in nodes}
    outgoing = {i: [] for i in nodes}
    pairs = set()
    for e in flow.edges:
        if e.source not in nodes or e.target not in nodes:
            raise ValueError('連線指向不存在的節點')
        if (e.source, e.target) in pairs:
            raise ValueError('連線重複')
        pairs.add((e.source, e.target))
        incoming[e.target].append(e.source)
        outgoing[e.source].append(e.target)
    if any(len(v) > 1 for v in [*incoming.values(), *outgoing.values()]):
        raise ValueError('圖片流程目前不支援任意分支')
    roots = [i for i in nodes if not incoming[i]]
    if len(roots) != 1:
        raise ValueError('流程不可循環或有未連接節點，必須只有一個圖片入口')
    order = []
    current = roots[0]
    while current not in order:
        order.append(current)
        if not outgoing[current]:
            break
        current = outgoing[current][0]
    if len(order) != len(nodes) or outgoing[order[-1]]:
        raise ValueError('流程不可循環或有未連接節點')
    kinds = [nodes[i].data.kind for i in order]
    for index, kind in enumerate(kinds):
        if kind in OFFLINE_AUGMENTATION_KINDS and any(previous in YOLO_AUGMENTATION_KINDS for previous in kinds[:index]):
            raise ValueError('固定副本擴增必須放在 YOLO 訓練時擴增之前')
        if kind in AUGMENTATION_KINDS and (
            index == 0 or kinds[index-1] not in AUGMENTATION_KINDS | {'preprocess'}
            or any(later not in AUGMENTATION_KINDS | {'train_classifier', 'train_detector', 'validation', 'publish'} for later in kinds[index+1:])
        ):
            raise ValueError('資料擴增節點必須放在模型前處理之後、分類／YOLO 訓練之前')
        if kind in IMAGE_PROCESSING_KINDS and (
            index == 0
            or kinds[index-1] not in IMAGE_PROCESSING_KINDS | {'input', 'train_input', 'align', 'crop'}
            or any(later in ('align', 'crop') for later in kinds[index+1:])
        ):
            raise ValueError('影像處理節點必須放在定位／ROI 之後、模型前處理之前')
    # Optional pixel operations do not relax the exact model, decision, or
    # training chains. Their own placement was checked above.
    core_kinds = [kind for kind in kinds if kind not in IMAGE_PROCESSING_KINDS | AUGMENTATION_KINDS]
    mode = 'train' if kinds[0] == 'train_input' else 'inference'
    candidates = []
    for method in ('patchcore', 'classifier', 'detector', 'pixel_compare'):
        if mode == 'train' and method == 'pixel_compare':
            continue
        sample = template(method, 'align' in kinds, mode, crop='crop' in kinds)
        chain = [n.data.kind for n in sample.nodes if not (mode == 'inference' and n.data.kind == 'memory_bank')]
        if 'crop' not in kinds:
            chain = [k for k in chain if k != 'crop']
        candidates.append(chain)
    if not any(core_kinds == candidate[:len(core_kinds)] if target_id is not None else core_kinds == candidate for candidate in candidates):
        raise ValueError('節點型態或順序錯誤；請使用對應方法與 Train／Inference 流程')
    if 'patchcore' in kinds and not _bank_connected:
        raise ValueError('PatchCore 評分需要連接已完成的 Memory Bank')
    return [nodes[i] for i in order]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def fingerprint(project: Project, model_signature='', target_id=None):
    order = validate_flow(project.workflow, target_id=target_id)
    return digest({'golden': project.golden_id, 'roi': project.roi.model_dump(),
                   'template': project.template_roi.model_dump() if project.template_roi else None,
                   'nodes': [{'id': n.id, **n.data.model_dump(exclude={'label'})} for n in order],
                   'model': model_signature, 'score_version': 3})
